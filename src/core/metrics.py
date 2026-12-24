"""Per-run latency and cost accounting (also visible per span in LangSmith)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class LlmUsage:
    purpose: str  # input_screen | summary | groundedness_judge
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0


@dataclass
class RunMetrics:
    price_in_per_m: float = 0.0
    price_out_per_m: float = 0.0
    stt_price_per_hour: float = 0.0
    stage_ms: dict[str, int] = field(default_factory=dict)
    llm_calls: list[dict] = field(default_factory=list)
    stt: dict = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter)

    def add_stage_time(self, stage: str, ms: int) -> None:
        self.stage_ms[stage] = self.stage_ms.get(stage, 0) + ms

    def record_llm(self, u: LlmUsage) -> float:
        cost = round((u.input_tokens * self.price_in_per_m + u.output_tokens * self.price_out_per_m) / 1_000_000, 6)
        self.llm_calls.append({**u.__dict__, "cost_usd": cost})
        return cost

    def to_dict(self) -> dict:
        llm_cost = sum(c["cost_usd"] for c in self.llm_calls)
        stt_cost = float(self.stt.get("cost_usd", 0.0))
        return {
            "total_ms": int((time.perf_counter() - self._t0) * 1000),
            "stage_ms": self.stage_ms,
            "llm_calls": self.llm_calls,
            "llm_tokens": {"input": sum(c["input_tokens"] for c in self.llm_calls),
                           "output": sum(c["output_tokens"] for c in self.llm_calls)},
            "stt": self.stt,
            "cost_usd": {"stt": round(stt_cost, 6), "llm": round(llm_cost, 6), "total": round(stt_cost + llm_cost, 6)},
        }
