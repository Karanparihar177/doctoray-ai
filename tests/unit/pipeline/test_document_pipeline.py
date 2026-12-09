import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.runnables import RunnableLambda

from src.core.errors import PermanentError
from src.core.metrics import LlmUsage, RunMetrics
from src.guardrails import (
    DocumentInputGuardrails,
    DocumentInputVerdict,
    DocumentOutputGuardrails,
)
from src.integrations.document import DocumentExtractor
from src.integrations.llm import FallbackLlm, GeminiLlm, GroqLlm
from src.integrations.storage import LocalCopy
from src.pipeline.doc_nodes import DocumentDeps
from src.pipeline.doc_runner import run_document
from src.privacy import PiiRedactor
from src.summarization import (
    DocumentSummarizationService,
    DocumentSummary,
    DocumentSummaryResult,
)
from tests.fakes import FakeBackend, FakeDownloader

DOC_LINES = [
    "Lab Report for Patient John Doe, phone 98765 43210",
    "Hemoglobin is 13.5 g/dL and fasting glucose is 95 mg/dL.",
    "Prescribed paracetamol 500 mg twice a day for five days if fever persists.",
    "Follow up with primary physician in one week with repeat CBC.",
]


def _good_doc_summary() -> DocumentSummary:
    return DocumentSummary(
        document_type="lab_report",
        overview="Lab report showing hemoglobin 13.5 g/dL and fasting glucose 95 mg/dL.",
        key_medical_details=[
            "Hemoglobin: 13.5 g/dL",
            "Fasting glucose: 95 mg/dL",
            "Paracetamol 500 mg twice a day for five days",
        ],
        diagnoses_and_impressions=["Mild viral fever"],
        abnormal_or_critical_data=["Elevated CRP 18 mg/L"],
    )


class _FakeDocLLM:
    model_name = "gemini-fake"

    def __init__(self, summaries, verdict=None, sink=None):
        self.summaries = list(summaries)
        self.verdict = verdict or DocumentInputVerdict(
            is_clinical_document=True, contains_prompt_injection=False, unsafe_request=False
        )
        self.calls, self.seen, self.sink = 0, "", sink

    def classify_document(self, excerpt):
        self.seen += excerpt
        self.sink and self.sink(LlmUsage("document_input_screen", self.model_name, 80, 10, 5))
        return self.verdict

    def summarise(self, text, feedback=None):
        self.calls += 1
        self.seen += text
        self.sink and self.sink(LlmUsage("document_summary", self.model_name, 500, 150, 40))
        return DocumentSummaryResult(self.summaries.pop(0), None)

    def judge_groundedness(self, text, summary):
        return []


def test_document_extractor_text_and_image_ocr(settings, tmp_path):
    txt = tmp_path / "note.txt"
    txt.write_text("Patient has headache for three days.", encoding="utf-8")
    ext = DocumentExtractor(settings.llm)
    assert ext.extract(txt) == "Patient has headache for three days."

    img = tmp_path / "rx.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    class _FakeVision:
        def invoke(self, messages, config=None):
            return SimpleNamespace(content="Rx: Paracetamol 500 mg twice daily")

    ext_vision = DocumentExtractor(settings.llm, vision_model=_FakeVision())
    assert "Paracetamol 500 mg" in ext_vision.extract(img)

    bad = tmp_path / "archive.zip"
    bad.write_bytes(b"PK")
    with pytest.raises(PermanentError, match="unsupported document format"):
        ext.extract(bad)


def test_document_extractor_pdf_uses_pypdf(settings, monkeypatch, tmp_path):
    pdf = tmp_path / "lab.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    class _FakePage:
        def extract_text(self):
            return "Hemoglobin: 13.5 g/dL. Patient advised plenty of water."

    class _FakeReader:
        def __init__(self, path):
            self.pages = [_FakePage()]

    import pypdf
    monkeypatch.setattr(pypdf, "PdfReader", _FakeReader)
    assert "Hemoglobin: 13.5 g/dL" in DocumentExtractor(settings.llm).extract(pdf)


def test_run_document_end_to_end_txt_with_separate_schema_guardrails_and_report(settings, tmp_path):
    doc = tmp_path / "lab.txt"
    doc.write_text("\n".join(DOC_LINES), encoding="utf-8")

    metrics = RunMetrics()
    llm = _FakeDocLLM([_good_doc_summary()], sink=metrics.record_llm)
    backend = FakeBackend()
    deps = DocumentDeps(
        settings=settings,
        backend=backend,
        downloader=FakeDownloader(),
        doc_extractor=DocumentExtractor(settings.llm),
        llm=llm,
        pii=PiiRedactor("regex"),
        input_guard=DocumentInputGuardrails(settings.guardrails, llm),
        output_guard=DocumentOutputGuardrails(settings.guardrails, llm),
        metrics=metrics,
        local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy),
        workdir=Path(settings.storage.work_dir) / "doc1",
    )

    result = run_document("D-100", source=str(doc), settings=settings, deps=deps)
    assert result["report_type"] == "document_summary"
    assert result["document_type"] == "lab_report"
    assert result["status"] == "completed" and result["exit_code"] == 0
    assert result["summary_saved"] is True
    assert "98765" not in llm.seen and "<PHONE_NUMBER>" in llm.seen

    (did, payload), = backend.document_summaries
    assert backend.summaries == []
    assert did == "D-100" and payload["status"] == 1
    assert payload["documentType"] == "lab_report"
    assert payload["metadata"]["sourceType"] == "document"
    assert "Paracetamol" in payload["summary"] or "paracetamol" in payload["summary"]

    out_dir = Path(settings.storage.output_dir) / "D-100"
    assert {p.name for p in out_dir.iterdir()} == {"document_text.json", "document_summary.json", "document_run_report.json"}
    assert not deps.workdir.exists()


def test_document_schema_failure_does_not_reject_and_gives_overall_understanding(settings, tmp_path):
    doc = tmp_path / "note.txt"
    doc.write_text("\n".join(DOC_LINES), encoding="utf-8")

    class _NoneSummaryLLM(_FakeDocLLM):
        def summarise(self, text, feedback=None):
            self.calls += 1
            return DocumentSummaryResult(None, "schema mismatch")

    metrics = RunMetrics()
    llm = _NoneSummaryLLM([], sink=metrics.record_llm)
    backend = FakeBackend()
    deps = DocumentDeps(
        settings=settings,
        backend=backend,
        downloader=FakeDownloader(),
        doc_extractor=DocumentExtractor(settings.llm),
        llm=llm,
        pii=PiiRedactor("regex"),
        input_guard=DocumentInputGuardrails(settings.guardrails, llm),
        output_guard=DocumentOutputGuardrails(settings.guardrails, llm),
        metrics=metrics,
        local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy),
        workdir=Path(settings.storage.work_dir) / "doc_fallback",
    )

    result = run_document("D-FB", source=str(doc), settings=settings, deps=deps)
    assert result["status"] == "completed" and result["exit_code"] == 0
    assert result["summary_saved"] is True
    assert len(backend.document_summaries) == 1
    assert backend.document_summaries[0][1]["status"] == 1
    assert "Hemoglobin" in backend.document_summaries[0][1]["summary"]


def test_document_input_guardrail_blocks_non_clinical_document(settings, tmp_path):
    doc = tmp_path / "recipe.txt"
    doc.write_text("Mix flour, sugar, eggs, and butter in a bowl and bake at 180C for thirty minutes.", encoding="utf-8")

    metrics = RunMetrics()
    verdict = DocumentInputVerdict(
        is_clinical_document=False, contains_prompt_injection=False, unsafe_request=False, reason="cooking recipe"
    )
    llm = _FakeDocLLM([_good_doc_summary()], verdict=verdict, sink=metrics.record_llm)
    deps = DocumentDeps(
        settings=settings,
        backend=FakeBackend(),
        downloader=FakeDownloader(),
        doc_extractor=DocumentExtractor(settings.llm),
        llm=llm,
        pii=PiiRedactor("regex"),
        input_guard=DocumentInputGuardrails(settings.guardrails, llm),
        output_guard=DocumentOutputGuardrails(settings.guardrails, llm),
        metrics=metrics,
        local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy),
        workdir=Path(settings.storage.work_dir) / "doc_block",
    )
    res = run_document("D-BLK", source=str(doc), settings=settings, deps=deps)
    assert res["status"] == "blocked" and res["exit_code"] == 2 and llm.calls == 0
    assert any("non_clinical_document" in r for r in res["block_reasons"])


def test_document_summarization_service_uses_llm_fallback(settings):
    class _FailingChat:
        def with_structured_output(self, schema, include_raw=True):
            def _run(msgs, config=None):
                raise RuntimeError("Gemini 503 overloaded")
            return RunnableLambda(_run)

    class _GroqChat:
        def with_structured_output(self, schema, include_raw=True):
            def _run(msgs, config=None):
                raw = SimpleNamespace(usage_metadata={"input_tokens": 50, "output_tokens": 20})
                return {"parsed": _good_doc_summary(), "parsing_error": None, "raw": raw}
            return RunnableLambda(_run)

    usages = []
    fb = FallbackLlm(
        GeminiLlm(settings.llm, chat_model=_FailingChat(), usage_sink=usages.append),
        GroqLlm(settings.llm, chat_model=_GroqChat(), usage_sink=usages.append),
    )
    svc = DocumentSummarizationService(fb, "English")
    res = svc.summarise("\n".join(DOC_LINES))
    assert res.parse_error is None
    assert isinstance(res.summary, DocumentSummary)
    assert res.summary.document_type == "lab_report"
    assert len(usages) == 1 and usages[0].purpose == "document_summary"


def test_run_document_failure_reports_status_2(settings, tmp_path):
    unsupported = tmp_path / "bad.zip"
    unsupported.write_bytes(b"PK")
    metrics = RunMetrics()
    llm = _FakeDocLLM([_good_doc_summary()], sink=metrics.record_llm)
    backend = FakeBackend()
    deps = DocumentDeps(
        settings=settings,
        backend=backend,
        downloader=FakeDownloader(),
        doc_extractor=DocumentExtractor(settings.llm),
        llm=llm,
        pii=PiiRedactor("regex"),
        input_guard=DocumentInputGuardrails(settings.guardrails, llm),
        output_guard=DocumentOutputGuardrails(settings.guardrails, llm),
        metrics=metrics,
        local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy),
        workdir=Path(settings.storage.work_dir) / "doc2",
    )

    result = run_document("D-404", source=str(unsupported), settings=settings, deps=deps)
    assert result["status"] == "failed" and result["exit_code"] == 1
    assert backend.summaries == []
    assert len(backend.document_summaries) == 1
    assert backend.document_summaries[0][1]["status"] == 2
    assert "unsupported document format" in backend.document_summaries[0][1]["errorMessage"]


def test_document_cli_config_error(monkeypatch, capsys):
    from src.cli.document import main
    from src.core.config import get_settings

    for var in ("GEMINI_API_KEY", "GROQ_API_KEY", "GROQ_LLM_API_KEY"):
        monkeypatch.setenv(var, "")
    get_settings.cache_clear()
    assert main(["doc.txt", "--dry-run"]) == 4
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "config_error"
    get_settings.cache_clear()
