
from langgraph.graph import StateGraph, START, END

from agents.research_agent import (
    planning_node,
    retrieval_node,
    synthesis_node,
    citation_check_node
)

from agents.verified_research_agent import (
    VerifiedResearchState,
    semantic_verification_node,
    repair_retrieval_node,
    decide_after_verification,
    verified_finalize_node
)


def build_resumable_graph(checkpointer):

    graph = StateGraph(VerifiedResearchState)

    graph.add_node("planner", planning_node)

    graph.add_node("retriever", retrieval_node)

    graph.add_node("synthesizer", synthesis_node)

    graph.add_node(
        "citation_checker",
        citation_check_node
    )

    graph.add_node(
        "semantic_verifier",
        semantic_verification_node
    )

    graph.add_node(
        "repair_retriever",
        repair_retrieval_node
    )

    graph.add_node(
        "finalizer",
        verified_finalize_node
    )

    graph.add_edge(START, "planner")

    graph.add_edge("planner", "retriever")

    graph.add_edge("retriever", "synthesizer")

    graph.add_edge(
        "synthesizer",
        "citation_checker"
    )

    graph.add_edge(
        "citation_checker",
        "semantic_verifier"
    )

    graph.add_conditional_edges(
        "semantic_verifier",
        decide_after_verification,
        {
            "repair": "repair_retriever",
            "finish": "finalizer"
        }
    )

    graph.add_edge(
        "repair_retriever",
        "synthesizer"
    )

    graph.add_edge("finalizer", END)

    return graph.compile(
        checkpointer=checkpointer
    )
