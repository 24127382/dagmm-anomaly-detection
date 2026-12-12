from __future__ import annotations

from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from agent.llm_provider import LLMProvider
from agent.nodes.chat import make_chat_node
from agent.nodes.patient_context import make_patient_reply_node, make_query_db_node
from agent.nodes.security import (
    DistilBertSecurityModel,
    extract_pii_node,
    load_security_model_node,
    rule_guard_node,
    security_model_from_env,
    verify_node,
)
from agent.state import AgentState


def _route_after_guard(state: AgentState) -> Literal["end", "verify"]:
    if state.get("is_blocked"):
        return "end"
    return "verify"


def _route_after_verify(state: AgentState) -> Literal["end", "chat", "query"]:
    if state.get("is_blocked") or not state.get("security_verified", False):
        return "end"
    return "query" if state.get("intent") == "query" else "chat"


def _route_after_query(state: AgentState) -> Literal["end", "pii"]:
    if state.get("intent") in {"clarify", "blocked"}:
        return "end"
    return "pii"


def build_graph(repo: Any, llm: LLMProvider, security_model: DistilBertSecurityModel | None = None) -> Any:
    graph = StateGraph(AgentState)
    security_model = security_model or security_model_from_env()

    graph.add_node("rule_guard", rule_guard_node)
    graph.add_node("load_security_model", lambda state: load_security_model_node(state, security_model=security_model))
    graph.add_node("verify", lambda state: verify_node(state, security_model=security_model))
    graph.add_node("chat", make_chat_node(llm))
    graph.add_node("query_db", make_query_db_node(repo))
    graph.add_node("extract_pii", extract_pii_node)
    graph.add_node("patient_reply", make_patient_reply_node(llm))

    graph.add_edge(START, "rule_guard")
    graph.add_conditional_edges(
        "rule_guard",
        _route_after_guard,
        {
            "end": END,
            "verify": "load_security_model",
        },
    )
    graph.add_edge("load_security_model", "verify")
    graph.add_conditional_edges(
        "verify", _route_after_verify,
        {"end": END, "chat": "chat", "query": "query_db"},
    )
    graph.add_edge("chat", END)
    graph.add_conditional_edges(
        "query_db",
        _route_after_query,
        {
            "end": END,
            "pii": "extract_pii",
        },
    )
    graph.add_edge("extract_pii", "patient_reply")
    graph.add_edge("patient_reply", END)

    return graph.compile()
