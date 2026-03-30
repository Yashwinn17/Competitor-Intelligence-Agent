"""Subgraph 2: Financial Analysis

Self-contained LangGraph that fetches financial data for each competitor,
analyzes competitive positioning, then produces a comparative analysis.

Consumes research data from Subgraph 1 (passed in by the orchestrator),
but doesn't import or reference the research subgraph directly.
"""

from __future__ import annotations
import json
import logging

from langgraph.graph import StateGraph, START, END
from langgraph.types import Send

from src.json_utils import parse_llm_json
from src.models import FinancialAnalysisState, FinancialMetrics, CompetitivePosition
from src.tools import get_financials, get_position
from src.prompts import FINANCIAL_COMPARISON_PROMPT
from src.llm_provider import get_llm

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


# ─── Nodes ───────────────────────────────────────────────────────────

def dispatch_analysis(state: FinancialAnalysisState) -> list[Send]:
    """Fan out financial analysis for each company."""
    all_companies = [state.request.target_company] + state.request.competitors
    logger.info(f"💰 Dispatching financial analysis for {len(all_companies)} companies")
    return [
        Send("analyze_company", {
            "request": state.request,
            "research_data": state.research_data,
            "financial_metrics": [],
            "competitive_positions": [],
            "errors": [],
            "_company": company,
        })
        for company in all_companies
    ]


def analyze_company(state: FinancialAnalysisState) -> dict:
    """Fetch financials and competitive position for one company."""
    company = getattr(state, "_company", "Unknown")
    logger.info(f"  💳 Analyzing financials: {company}")

    try:
        metrics = get_financials(company)
        position = get_position(company)

        logger.info(f"  ✅ {company}: Revenue={metrics.revenue_estimate}, "
                     f"Growth={metrics.revenue_growth}, Tier={position.pricing_tier}")

        return {
            "financial_metrics": [metrics],
            "competitive_positions": [position],
        }
    except Exception as e:
        logger.error(f"  ❌ Financial analysis failed for {company}: {e}")
        return {"errors": [f"{company}: {str(e)}"]}


def comparative_analysis(state: FinancialAnalysisState) -> dict:
    """LLM-powered comparative analysis across all competitors."""
    logger.info(f"📊 Running comparative analysis across {len(state.financial_metrics)} companies")

    try:
        llm = get_llm()
        chain = FINANCIAL_COMPARISON_PROMPT | llm

        financial_summary = "\n\n".join([
            f"**{m.company}**: Revenue={m.revenue_estimate}, Growth={m.revenue_growth}, "
            f"Market Cap={m.market_cap}, Margin={m.profit_margin}, P/E={m.pe_ratio}"
            for m in state.financial_metrics
        ])

        response = chain.invoke({
            "industry": state.request.industry,
            "financial_data": financial_summary,
        })

        comparison = parse_llm_json(response.content)
        logger.info(f"  ✅ Financial leader: {comparison.get('financial_leader', 'N/A')}")

    except Exception as e:
        logger.warning(f"  Comparative analysis LLM failed: {e}")

    return {"analysis_complete": True}


# ─── Build Subgraph ──────────────────────────────────────────────────

def build_financial_analysis_subgraph() -> StateGraph:
    """Build the financial analysis subgraph.

    Flow: dispatch → parallel analyze_company × N → comparative_analysis
    """
    graph = StateGraph(FinancialAnalysisState)

    graph.add_node("analyze_company", analyze_company)
    graph.add_node("comparative_analysis", comparative_analysis)

    graph.add_conditional_edges(START, dispatch_analysis, ["analyze_company"])
    graph.add_edge("analyze_company", "comparative_analysis")
    graph.add_edge("comparative_analysis", END)

    return graph.compile()
