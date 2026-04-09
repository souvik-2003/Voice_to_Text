"""
LangGraph Workflow — constructs and compiles the Voice-to-Text pipeline.

Defines the complete state graph with conditional edges and
human-in-the-loop support for the clarification flow.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import VoiceToTextState
from graph.nodes import (
    voice_input_node,
    noise_separation_node,
    noise_removal_node,
    transcription_node,
    vocab_correction_node,
    grammar_check_node,
    clarification_check_node,
    apply_clarification_node,
    final_output_node,
)
from utils.helpers import logger


def _route_after_grammar_check(state: dict) -> str:
    """
    Conditional routing after grammar check.

    If issues are found, route to clarification.
    Otherwise, go straight to final output.
    """
    if state.get("error_message"):
        return "final_output"

    if state.get("has_issues", False):
        return "clarification_check"
    else:
        return "final_output"


def _route_after_clarification(state: dict) -> str:
    """
    After applying clarification, re-run grammar check to verify fixes.
    """
    return "grammar_check"


def build_workflow() -> StateGraph:
    """
    Build the LangGraph StateGraph for the Voice-to-Text pipeline.

    Pipeline flow:
        voice_input → noise_separation → noise_removal → transcription
        → grammar_check → [if issues] → clarification_check (pause)
                        → apply_clarification → grammar_check (loop)
                       → [if clean] → final_output

    Returns:
        Compiled StateGraph.
    """
    logger.info("Building LangGraph workflow...")

    workflow = StateGraph(VoiceToTextState)

    # ── Add Nodes ────────────────────────────────────────────────
    workflow.add_node("voice_input", voice_input_node)
    workflow.add_node("noise_separation", noise_separation_node)
    workflow.add_node("noise_removal", noise_removal_node)
    workflow.add_node("transcription", transcription_node)
    workflow.add_node("vocab_correction", vocab_correction_node)
    workflow.add_node("grammar_check", grammar_check_node)
    workflow.add_node("clarification_check", clarification_check_node)
    workflow.add_node("apply_clarification", apply_clarification_node)
    workflow.add_node("final_output", final_output_node)

    # ── Set Entry Point ──────────────────────────────────────────
    workflow.set_entry_point("voice_input")

    # ── Add Linear Edges ─────────────────────────────────────────
    workflow.add_edge("voice_input", "noise_separation")
    workflow.add_edge("noise_separation", "noise_removal")
    workflow.add_edge("noise_removal", "transcription")
    workflow.add_edge("transcription", "vocab_correction")
    workflow.add_edge("vocab_correction", "grammar_check")

    # ── Conditional Edge: Grammar Check → Clarification or Output ─
    workflow.add_conditional_edges(
        "grammar_check",
        _route_after_grammar_check,
        {
            "clarification_check": "clarification_check",
            "final_output": "final_output",
        },
    )

    # ── Clarification Flow ───────────────────────────────────────
    # After clarification_check, the graph pauses for human input.
    # Once resumed, it goes to apply_clarification.
    workflow.add_edge("clarification_check", "apply_clarification")

    # After applying clarification, loop back to grammar check
    workflow.add_conditional_edges(
        "apply_clarification",
        _route_after_clarification,
        {
            "grammar_check": "grammar_check",
        },
    )

    # ── Final Output → END ───────────────────────────────────────
    workflow.add_edge("final_output", END)

    logger.info("Workflow built successfully")
    return workflow


def compile_workflow(checkpointer=None):
    """
    Compile the workflow with an optional checkpointer.

    Args:
        checkpointer: LangGraph checkpointer for state persistence.
                      Defaults to MemorySaver.

    Returns:
        Compiled graph ready for invocation.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    workflow = build_workflow()

    # Compile with interrupt_before at clarification_check
    # This pauses execution before clarification_check runs,
    # allowing the Streamlit UI to show issues and collect input.
    compiled = workflow.compile(
        checkpointer=checkpointer,
        interrupt_before=["clarification_check"],
    )

    logger.info("Workflow compiled with interrupt at clarification_check")
    return compiled
