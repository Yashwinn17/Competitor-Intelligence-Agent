"""Subgraph 1: Web Research

A self-contained LangGraph that researches each competitor independently.
Uses Send() for parallel research (reusing Day 10's pattern), then
a synthesis node to extract insights from raw data.

This subgraph has its OWN state type (WebResearchState) — it doesn't
know about financial analysis or report generation. That's the point
of modular composition.
"""

from __future__ import annotations
import json
import logging

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from src.json_utils import parse_llm_json
from src.models import WebResearchState, CompetitorResearch
from src.tools import search_company
from src.prompts import RESEARCH_SYNTHESIS_PROMPT
from src.llm_provider import get_llm

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


# ─── Nodes ───────────────────────────────────────────────────────────

def dispatch_research(state: WebResearchState) -> list[Send]:
    """Fan out to research each competitor in parallel."""
    all_companies = [state.request.target_company] + state.request.competitors
    logger.info(f"🔍 Dispatching research for {len(all_companies)} companies")
    return [
        Send("research_company", {
            "request": state.request,
            "competitor_research": [],
            "errors": [],
        } | {"_company": company})
        for company in all_companies
    ]


def research_company(state: WebResearchState) -> dict:
    """Research a single company — fetch data + LLM synthesis."""
    company = getattr(state, "_company", None)
    if not company:
        # Fallback: extract from request
        already_done = {r.company for r in state.competitor_research}
        all_companies = [state.request.target_company] + state.request.competitors
        remaining = [c for c in all_companies if c not in already_done]
        company = remaining[0] if remaining else "Unknown"

    logger.info(f"  🔎 Researching {company}...")

    try:
        research = search_company(company)

        # LLM synthesis
        try:
            llm = get_llm()
            chain = RESEARCH_SYNTHESIS_PROMPT | llm
            response = chain.invoke({
                "company": company,
                "target_company": state.request.target_company,
                "industry": state.request.industry,
                "news": "\n".join(f"- {n}" for n in research.recent_news),
                "product_updates": "\n".join(f"- {p}" for p in research.product_updates),
                "strategic_moves": "\n".join(f"- {s}" for s in research.strategic_moves),
                "market_signals": "\n".join(f"- {m}" for m in research.market_signals),
            })
            synthesis = parse_llm_json(response.content)
            research.research_summary = synthesis.get("synthesis", research.research_summary)
        except Exception as e:
            logger.warning(f"  LLM synthesis failed for {company}: {e}")

        logger.info(f"  ✅ {company}: {len(research.recent_news)} news, "
                     f"{len(research.product_updates)} updates")
        return {"competitor_research": [research]}

    except Exception as e:
        logger.error(f"  ❌ Research failed for {company}: {e}")
        return {"errors": [f"{company}: {str(e)}"]}


def finalize_research(state: WebResearchState) -> dict:
    """Mark research phase as complete."""
    logger.info(f"📊 Research complete: {len(state.competitor_research)} companies researched")
    return {"research_complete": True}


# ─── Build Subgraph ──────────────────────────────────────────────────

def build_web_research_subgraph() -> StateGraph:
    """Build the web research subgraph.

    Flow: dispatch → parallel research_company × N → finalize
    """
    graph = StateGraph(WebResearchState)

    graph.add_node("research_company", research_company)
    graph.add_node("finalize", finalize_research)

    graph.add_conditional_edges(START, dispatch_research, ["research_company"])
    graph.add_edge("research_company", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
