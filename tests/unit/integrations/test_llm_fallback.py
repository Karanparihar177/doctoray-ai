from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from src.core.config import LlmSettings
from src.integrations.llm import FallbackLlm, GeminiLlm, GroqLlm, build_llm_provider


class _DemoSchema(BaseModel):
    answer: str


class _FakeChatModel:
    def __init__(self, answer: str | None = None, error: Exception | None = None):
        self._answer = answer
        self._error = error
        self.calls = 0

    def with_structured_output(self, schema, include_raw=True):
        def _run(messages, config=None):
            self.calls += 1
            if self._error:
                raise self._error
            raw = SimpleNamespace(usage_metadata={"input_tokens": 12, "output_tokens": 5})
            return {"parsed": schema(answer=self._answer), "parsing_error": None, "raw": raw}

        return RunnableLambda(_run)


def test_groq_llm_structured_output_and_usage():
    usages = []
    chat = _FakeChatModel(answer="ok-from-groq")
    llm = GroqLlm(LlmSettings(groq_llm_api_key="gq", groq_llm_model="llama-3.3-70b-versatile"),
                  chat_model=chat, usage_sink=usages.append)

    parsed, err = llm.structured(_DemoSchema, "sys", "usr", "summary")
    assert err is None
    assert parsed == _DemoSchema(answer="ok-from-groq")
    assert len(usages) == 1
    assert usages[0].model == "llama-3.3-70b-versatile"
    assert (usages[0].input_tokens, usages[0].output_tokens) == (12, 5)


def test_fallback_llm_uses_groq_when_gemini_fails():
    usages = []
    gemini = GeminiLlm(
        LlmSettings(gemini_api_key="gm", gemini_model="gemini-3.6-flash"),
        chat_model=_FakeChatModel(error=RuntimeError("Gemini 500 internal error")),
        usage_sink=usages.append,
    )
    groq = GroqLlm(
        LlmSettings(groq_llm_api_key="gq", groq_llm_model="llama-3.3-70b-versatile"),
        chat_model=_FakeChatModel(answer="fallback-summary"),
        usage_sink=usages.append,
    )
    fb = FallbackLlm(gemini, groq)

    parsed, err = fb.structured(_DemoSchema, "sys", "usr", "summary")
    assert err is None
    assert parsed == _DemoSchema(answer="fallback-summary")
    assert len(usages) == 1 and usages[0].model == "llama-3.3-70b-versatile"


def test_fallback_llm_skips_groq_when_gemini_succeeds():
    gemini_chat = _FakeChatModel(answer="gemini-summary")
    groq_chat = _FakeChatModel(answer="groq-summary")
    gemini = GeminiLlm(LlmSettings(gemini_api_key="gm"), chat_model=gemini_chat)
    groq = GroqLlm(LlmSettings(groq_llm_api_key="gq"), chat_model=groq_chat)

    parsed, err = FallbackLlm(gemini, groq).structured(_DemoSchema, "sys", "usr", "summary")
    assert err is None
    assert parsed == _DemoSchema(answer="gemini-summary")
    assert gemini_chat.calls == 1 and groq_chat.calls == 0


def test_build_llm_provider_selection_and_env_alias(monkeypatch):
    both = build_llm_provider(LlmSettings(gemini_api_key="gm", groq_llm_api_key="gq"))
    assert isinstance(both, FallbackLlm)
    assert isinstance(both.primary, GeminiLlm)
    assert isinstance(both.fallbacks[0], GroqLlm)

    only_gm = build_llm_provider(LlmSettings(gemini_api_key="gm", groq_llm_api_key=""))
    assert isinstance(only_gm, GeminiLlm)

    only_gq = build_llm_provider(LlmSettings(gemini_api_key="", groq_llm_api_key="gq"))
    assert isinstance(only_gq, GroqLlm)

    monkeypatch.setenv("GROQ_API_KEY", "shared-groq-key")
    monkeypatch.delenv("GROQ_LLM_API_KEY", raising=False)
    s = LlmSettings(_env_file=None, gemini_api_key="gm")
    assert s.groq_llm_api_key == "shared-groq-key"
