"""LangGraph wiring (no logic here; the stages are in nodes.py).

START -> fetch_videos -> extract_audio -> transcribe -> save_transcript -> input_guardrails
      -> blocked?  -> END
      -> summarise -> output_guardrails -> retry once (back to summarise) | save_summary -> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from src.pipeline.nodes import Pipeline
from src.pipeline.state import PipelineState

STAGES = ("fetch_videos", "extract_audio", "transcribe", "save_transcript", "input_guardrails",
          "summarise", "output_guardrails", "save_summary")


def build_graph(pipeline: Pipeline):
    g = StateGraph(PipelineState)
    for name in STAGES:
        g.add_node(name, getattr(pipeline, name))
    g.add_edge(START, "fetch_videos")
    g.add_edge("fetch_videos", "extract_audio")
    g.add_edge("extract_audio", "transcribe")
    g.add_edge("transcribe", "save_transcript")
    g.add_edge("save_transcript", "input_guardrails")
    g.add_conditional_edges("input_guardrails", pipeline.route_after_input, {"summarise": "summarise", "blocked": END})
    g.add_edge("summarise", "output_guardrails")
    g.add_conditional_edges("output_guardrails", pipeline.route_after_output, {"retry": "summarise", "save": "save_summary"})
    g.add_edge("save_summary", END)
    return g.compile()
