"""Shared fakes for the pipeline's ports (no network, no ffmpeg, no paid APIs)."""
from pathlib import Path

from src.core.metrics import LlmUsage, RunMetrics
from src.guardrails import InputGuardrails, InputVerdict, OutputGuardrails
from src.integrations.backend_api import build_document_summary_payload, build_summary_payload, build_transcript_payload
from src.integrations.storage import LocalCopy
from src.pipeline import Deps
from src.privacy import PiiRedactor
from src.summarization import ClinicalSummary, MedicationItem, SummaryItem, SummaryResult
from src.transcription import Segment, SttResult

CONSULT = [
    "Hello, tell me what brings you in today. My number is 98765 43210 if you need it",
    "I have had a headache for three days and some fever and it keeps getting worse at night",
    "Please take paracetamol 500 mg twice a day for five days and drink plenty of water",
    "Come back after one week if the fever continues or if the headache becomes severe",
]


class FakeBackend:
    """Records the JSON bodies the real client would send (built with the real payload builders)."""

    def __init__(self, refs=("s3://bucket/rec/1.mp4",), error=None):
        self.refs, self.error = list(refs), error
        self.transcripts, self.summaries, self.document_summaries = [], [], []

    def get_video_refs(self, appointment_id):
        if self.error:
            raise self.error
        return self.refs

    def get_document_refs(self, document_id):
        if self.error:
            raise self.error
        return self.refs

    def save_transcript(self, appointment_id, transcript, text, status=1, error_message=None, error=None):
        self.transcripts.append((appointment_id, build_transcript_payload(
            transcript, text, status=status, error_message=error_message, error=error)))

    def save_summary(self, appointment_id, summary, markdown, meta, status=1, error_message=None, error=None):
        self.summaries.append((appointment_id, build_summary_payload(
            summary, markdown, meta, status=status, error_message=error_message, error=error)))

    def save_document_summary(self, document_id, summary, markdown, meta, status=1, error_message=None, error=None):
        self.document_summaries.append((document_id, build_document_summary_payload(
            summary, markdown, meta, status=status, error_message=error_message, error=error)))


class FakeDownloader:
    def download(self, ref, dest_dir, stem):
        dest_dir.mkdir(parents=True, exist_ok=True)
        p = dest_dir / f"{stem}.mp4"
        p.write_bytes(b"video")
        return p


class FakeMedia:
    def extract_audio(self, video, out):
        out.write_bytes(b"audio")
        return out

    def duration(self, path):
        return 120.0


class FakeStt:
    name, model = "deepgram", "nova-3"

    def __init__(self, lines):
        self.lines = lines

    def transcribe(self, audio, language):
        return SttResult([Segment(i * 5.0, i * 5.0 + 4, "SPEAKER_0", t) for i, t in enumerate(self.lines)], "en", 20.0)


class FakeLLM:
    """Plays the summarizer, the input classifier and the groundedness judge."""

    model_name = "gemini-fake"

    def __init__(self, summaries, verdict=None, sink=None):
        self.summaries = list(summaries)
        self.verdict = verdict or InputVerdict(is_clinical_consultation=True, contains_prompt_injection=False, unsafe_request=False)
        self.calls, self.seen, self.sink = 0, "", sink

    def classify_input(self, excerpt):
        self.seen += excerpt
        self.sink and self.sink(LlmUsage("input_screen", self.model_name, 100, 10, 5))
        return self.verdict

    def summarise(self, text, feedback=None, hints=None):
        self.calls += 1
        self.seen += text
        self.sink and self.sink(LlmUsage("summary", self.model_name, 1000, 200, 50))
        return SummaryResult(self.summaries.pop(0), None)

    def judge_groundedness(self, text, summary):
        return []


def good() -> ClinicalSummary:
    return ClinicalSummary(
        overview="Patient reports headache and fever; the doctor advised paracetamol.",
        symptoms_and_history=[SummaryItem(text="Headache for three days with fever", speaker="patient",
                                          evidence_quote="a headache for three days and some fever")],
        medications=[MedicationItem(name="paracetamol", instruction="500 mg twice a day for five days",
                                    evidence_quote="take paracetamol 500 mg twice a day for five days")],
        advice_and_instructions=[SummaryItem(text="Drink plenty of water", speaker="doctor", evidence_quote="drink plenty of water")],
    )


def bad() -> ClinicalSummary:
    s = good()
    s.medications.append(MedicationItem(name="amoxicillin", evidence_quote="take amoxicillin"))
    return s


def make_deps(settings, lines=CONSULT, summaries=(), verdict=None, backend=None):
    metrics = RunMetrics(settings.llm.gemini_price_input_per_m, settings.llm.gemini_price_output_per_m,
                         settings.stt.deepgram_price_per_hour)
    llm = FakeLLM(summaries, verdict, metrics.record_llm)
    backend = backend or FakeBackend()
    deps = Deps(settings=settings, backend=backend, downloader=FakeDownloader(), media=FakeMedia(), stt=FakeStt(lines),
                llm=llm, pii=PiiRedactor("regex"), input_guard=InputGuardrails(settings.guardrails, llm),
                output_guard=OutputGuardrails(settings.guardrails, llm), metrics=metrics,
                local=LocalCopy(settings.storage.output_dir, settings.storage.save_local_copy),
                workdir=Path(settings.storage.work_dir) / "run1")
    return deps, backend, llm
