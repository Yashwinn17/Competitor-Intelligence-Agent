"""LangGraph subgraph composition — 3 nested graphs + 1 orchestrator.

Architecture:
    ┌──────────────────── ORCHESTRATOR GRAPH ──────────────────────┐
    │  init → web_research → financial_analysis → report_gen → END│
    │            │                  │                  │           │
    │   ┌───────┴────────┐  ┌─────┴──────┐  ┌───────┴────────┐  │
    │   │  SUBGRAPH 1    │  │ SUBGRAPH 2 │  │  SUBGRAPH 3    │  │
    │   │ plan→search→   │  │ fetch→     │  │ assess_threats→│  │
    │   │ synthesize     │  │ analyze    │  │ compile_report │  │
    │   └────────────────┘  └────────────┘  └────────────────┘  │
    └─────────────────────────────────────────────────────────────┘

Key concepts:
1. Each subgraph is a self-contained StateGraph with its OWN state type
2. Orchestrator invokes subgraphs as compiled graphs, mapping data in/out
3. Subgraphs are reusable — plug web_research_subgraph into any project
4. Error isolation: a subgraph failure doesn't crash the orchestrator
"""

from __future__ import annotations
import json
import logging
from datetime import datetime

from langgraph.graph import StateGraph, START, END

from src.models import (
    WebResearchState, CompetitorWebProfile, NewsItem, ProductInfo,
    FinancialAnalysisState, FinancialProfile, FinancialMetrics, MarketPosition,
    ReportGenerationState, CompetitorCard, IntelligenceReport,
    OrchestratorState,
)
from src.tools import get_company_info, get_financial_data
from src.prompts import (
    WEB_PROFILE_PROMPT, FINANCIAL_ANALYSIS_PROMPT,
    THREAT_ASSESSMENT_PROMPT, EXECUTIVE_REPORT_PROMPT,
)
from src.json_utils import parse_llm_json
from src.llm_provider import get_llm

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


# ═══════════════════════════════════════════════════════════════════════
# SUBGRAPH 1: Web Research
# ═══════════════════════════════════════════════════════════════════════

def wr_plan_queries(state: WebResearchState) -> dict:
    return {"research_queries": [
        f"{state.company_name} company overview",
        f"{state.company_name} recent news {state.industry}",
        f"{state.company_name} products services",
    ]}


def wr_search(state: WebResearchState) -> dict:
    logger.info(f"  🔍 Researching {state.company_name}...")
    try:
        info = get_company_info(state.company_name)
        return {"raw_findings": [json.dumps(info, indent=2)]}
    except Exception as e:
        return {"error": f"Search failed: {e}"}


def wr_synthesize(state: WebResearchState) -> dict:
    if state.error:
        return {"profile": CompetitorWebProfile(company_name=state.company_name)}

    raw = state.raw_findings[0] if state.raw_findings else "{}"
    raw_data = json.loads(raw)

    try:
        llm = get_llm()
        chain = WEB_PROFILE_PROMPT | llm
        response = chain.invoke({
            "company_name": state.company_name,
            "industry": state.industry,
            "raw_data": raw,
        })
        parsed = parse_llm_json(response.content)

        products = []
        for p in parsed.get("key_products", raw_data.get("products", [])):
            if isinstance(p, dict):
                products.append(ProductInfo(**{k: v for k, v in p.items() if k in ProductInfo.model_fields}))

        news = [NewsItem(title=n, source="web research") for n in raw_data.get("recent_news", []) if isinstance(n, str)]

        profile = CompetitorWebProfile(
            company_name=raw_data.get("company_name", state.company_name),
            industry=raw_data.get("industry", state.industry),
            headquarters=raw_data.get("headquarters", ""),
            founded=raw_data.get("founded", ""),
            employee_count=raw_data.get("employees", ""),
            description=parsed.get("description", raw_data.get("description", "")),
            recent_news=news,
            key_products=products,
            leadership=raw_data.get("leadership", []),
            recent_moves=parsed.get("recent_moves", raw_data.get("recent_moves", [])),
            web_presence_score=parsed.get("web_presence_score", 5.0),
        )
        return {"profile": profile}
    except Exception as e:
        logger.warning(f"  ⚠️ Synthesis failed for {state.company_name}: {e}")
        return {"profile": CompetitorWebProfile(
            company_name=raw_data.get("company_name", state.company_name),
            industry=raw_data.get("industry", state.industry),
            description=raw_data.get("description", ""),
        )}


def build_web_research_subgraph():
    sg = StateGraph(WebResearchState)
    sg.add_node("plan_queries", wr_plan_queries)
    sg.add_node("search", wr_search)
    sg.add_node("synthesize", wr_synthesize)
    sg.add_edge(START, "plan_queries")
    sg.add_edge("plan_queries", "search")
    sg.add_edge("search", "synthesize")
    sg.add_edge("synthesize", END)
    return sg.compile()


# ═══════════════════════════════════════════════════════════════════════
# SUBGRAPH 2: Financial Analysis
# ═══════════════════════════════════════════════════════════════════════

def fa_fetch_data(state: FinancialAnalysisState) -> dict:
    logger.info(f"  💰 Fetching financials for {state.company_name}...")
    try:
        data = get_financial_data(state.company_name)
        return {"financial_data": [json.dumps(data, indent=2)]}
    except Exception as e:
        return {"error": f"Financial fetch failed: {e}"}


def fa_analyze(state: FinancialAnalysisState) -> dict:
    if state.error:
        return {"profile": FinancialProfile(company_name=state.company_name)}

    fin_raw = state.financial_data[0] if state.financial_data else "{}"
    fin_data = json.loads(fin_raw)

    try:
        llm = get_llm()
        chain = FINANCIAL_ANALYSIS_PROMPT | llm
        web_summary = json.dumps({"description": state.web_profile.description, "employees": state.web_profile.employee_count}) if state.web_profile else "N/A"
        response = chain.invoke({
            "company_name": state.company_name, "industry": state.industry,
            "financial_data": fin_raw, "company_profile": web_summary,
        })
        parsed = parse_llm_json(response.content)

        metrics = FinancialMetrics(
            revenue=fin_data.get("revenue", ""), revenue_growth_yoy=fin_data.get("revenue_growth_yoy", ""),
            profit_margin=fin_data.get("profit_margin", ""), market_cap=fin_data.get("market_cap", ""),
            pe_ratio=fin_data.get("pe_ratio", ""), debt_to_equity=fin_data.get("debt_to_equity", ""),
            free_cash_flow=fin_data.get("free_cash_flow", ""), rd_spend=fin_data.get("rd_spend", ""),
        )
        market = MarketPosition(
            market_share_estimate=fin_data.get("market_share_estimate", ""),
            market_rank=parsed.get("market_rank", ""),
            growth_trajectory=parsed.get("growth_trajectory", "stable"),
            competitive_moat=fin_data.get("competitive_moat", []),
            vulnerabilities=fin_data.get("vulnerabilities", []),
        )
        return {"profile": FinancialProfile(
            company_name=state.company_name, metrics=metrics, market_position=market,
            financial_health=parsed.get("financial_health", "moderate"),
            investment_thesis=parsed.get("investment_thesis", ""),
            risks=parsed.get("risks", []), opportunities=parsed.get("opportunities", []),
        )}
    except Exception as e:
        logger.warning(f"  ⚠️ Financial analysis failed for {state.company_name}: {e}")
        return {"profile": FinancialProfile(company_name=state.company_name)}


def build_financial_analysis_subgraph():
    sg = StateGraph(FinancialAnalysisState)
    sg.add_node("fetch_data", fa_fetch_data)
    sg.add_node("analyze", fa_analyze)
    sg.add_edge(START, "fetch_data")
    sg.add_edge("fetch_data", "analyze")
    sg.add_edge("analyze", END)
    return sg.compile()


# ═══════════════════════════════════════════════════════════════════════
# SUBGRAPH 3: Report Generation
# ═══════════════════════════════════════════════════════════════════════

def rg_assess_threats(state: ReportGenerationState) -> dict:
    logger.info(f"  📊 Assessing threats for {len(state.competitor_cards)} competitors...")
    llm = get_llm()
    assessed = []
    for card in state.competitor_cards:
        try:
            chain = THREAT_ASSESSMENT_PROMPT | llm
            response = chain.invoke({
                "competitor": card.company_name, "your_company": state.your_company,
                "industry": state.industry,
                "web_summary": json.dumps({"description": card.web_profile.description, "products": len(card.web_profile.key_products), "recent_moves": card.web_profile.recent_moves}),
                "financial_summary": json.dumps({"revenue": card.financial_profile.metrics.revenue, "growth": card.financial_profile.metrics.revenue_growth_yoy, "health": card.financial_profile.financial_health, "moat": card.financial_profile.market_position.competitive_moat}),
            })
            parsed = parse_llm_json(response.content)
            card.threat_level = parsed.get("threat_level", "moderate")
            card.threat_score = parsed.get("threat_score", 50)
            card.strategic_implications = parsed.get("strategic_implications", [])
        except Exception as e:
            logger.warning(f"  ⚠️ Threat assessment failed for {card.company_name}: {e}")
        assessed.append(card)
    return {"competitor_cards": assessed}


def rg_compile_report(state: ReportGenerationState) -> dict:
    logger.info("  📝 Compiling executive report...")
    try:
        llm = get_llm()
        chain = EXECUTIVE_REPORT_PROMPT | llm
        summaries = [{"company": c.company_name, "threat_level": c.threat_level, "threat_score": c.threat_score, "revenue": c.financial_profile.metrics.revenue, "health": c.financial_profile.financial_health} for c in state.competitor_cards]
        response = chain.invoke({"your_company": state.your_company, "industry": state.industry, "competitor_summaries": json.dumps(summaries, indent=2)})
        parsed = parse_llm_json(response.content)
        report = IntelligenceReport(
            title=f"Competitive Intelligence Report: {state.your_company}",
            generated_at=datetime.now().isoformat(), your_company=state.your_company, industry=state.industry,
            competitor_cards=state.competitor_cards,
            market_landscape_summary=parsed.get("market_landscape_summary", ""),
            key_threats=parsed.get("key_threats", []),
            strategic_recommendations=parsed.get("strategic_recommendations", []),
            executive_summary=parsed.get("executive_summary", ""),
        )
    except Exception as e:
        logger.warning(f"  ⚠️ Report compilation failed: {e}")
        report = IntelligenceReport(
            title=f"Competitive Intelligence Report: {state.your_company}",
            generated_at=datetime.now().isoformat(), your_company=state.your_company, industry=state.industry,
            competitor_cards=state.competitor_cards,
            executive_summary=f"Analysis of {len(state.competitor_cards)} competitors complete.",
        )
    report.markdown_report = _generate_markdown(report)
    return {"report": report}


def _generate_markdown(report: IntelligenceReport) -> str:
    lines = [f"# {report.title}", f"*Generated: {report.generated_at}*", f"*Industry: {report.industry}*", "", "## Executive Summary", report.executive_summary, "", "## Market Landscape", report.market_landscape_summary, "", "## Key Threats"]
    for t in report.key_threats:
        lines.append(f"- {t}")
    lines.extend(["", "## Competitor Analysis"])
    for card in sorted(report.competitor_cards, key=lambda c: c.threat_score, reverse=True):
        wp, fp = card.web_profile, card.financial_profile
        lines.extend([
            f"### {card.company_name}", f"**Threat Level:** {card.threat_level.upper()} ({card.threat_score}/100)", "",
            f"**Overview:** {wp.description}",
            f"**HQ:** {wp.headquarters} | **Founded:** {wp.founded} | **Employees:** {wp.employee_count}", "",
            "**Financials:**", "| Metric | Value |", "|--------|-------|",
            f"| Revenue | {fp.metrics.revenue} |", f"| Growth YoY | {fp.metrics.revenue_growth_yoy} |",
            f"| Profit Margin | {fp.metrics.profit_margin} |", f"| Market Cap | {fp.metrics.market_cap} |",
            f"| Health | {fp.financial_health} |", "", "**Products:**",
        ])
        for p in wp.key_products[:4]:
            lines.append(f"- {p.name} ({p.category})")
        if card.strategic_implications:
            lines.append("\n**Strategic Implications:**")
            for s in card.strategic_implications:
                lines.append(f"- {s}")
        lines.append("")
    lines.extend(["## Strategic Recommendations"])
    for i, rec in enumerate(report.strategic_recommendations, 1):
        lines.append(f"{i}. {rec}")
    lines.extend(["", "---", "*Competitor Intelligence Pipeline — Day 12/84*"])
    return "\n".join(lines)


def build_report_generation_subgraph():
    sg = StateGraph(ReportGenerationState)
    sg.add_node("assess_threats", rg_assess_threats)
    sg.add_node("compile_report", rg_compile_report)
    sg.add_edge(START, "assess_threats")
    sg.add_edge("assess_threats", "compile_report")
    sg.add_edge("compile_report", END)
    return sg.compile()


# ═══════════════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════════════

def init_node(state: OrchestratorState) -> dict:
    logger.info(f"🚀 Starting intelligence pipeline for {state.your_company}")
    return {"current_stage": "web_research", "processing_log": [f"[{datetime.now().strftime('%H:%M:%S')}] Pipeline started. {len(state.competitors)} competitors."]}


def web_research_node(state: OrchestratorState) -> dict:
    logger.info("📡 Phase 1: Web Research")
    subgraph = build_web_research_subgraph()
    profiles = []
    for company in state.competitors:
        try:
            result = subgraph.invoke(WebResearchState(company_name=company, industry=state.industry))
            profile = result.get("profile") if isinstance(result, dict) else result.profile
            if isinstance(profile, dict):
                profile = CompetitorWebProfile(**profile)
            profiles.append(profile or CompetitorWebProfile(company_name=company))
            logger.info(f"  ✅ {company}")
        except Exception as e:
            logger.error(f"  ❌ {company}: {e}")
            profiles.append(CompetitorWebProfile(company_name=company))
    return {"web_profiles": profiles, "current_stage": "financial_analysis", "processing_log": state.processing_log + [f"[{datetime.now().strftime('%H:%M:%S')}] Web research complete."]}


def financial_analysis_node(state: OrchestratorState) -> dict:
    logger.info("💰 Phase 2: Financial Analysis")
    subgraph = build_financial_analysis_subgraph()
    profiles = []
    for wp in state.web_profiles:
        try:
            result = subgraph.invoke(FinancialAnalysisState(company_name=wp.company_name, industry=state.industry, web_profile=wp))
            profile = result.get("profile") if isinstance(result, dict) else result.profile
            if isinstance(profile, dict):
                profile = FinancialProfile(**profile)
            profiles.append(profile or FinancialProfile(company_name=wp.company_name))
            logger.info(f"  ✅ {wp.company_name}")
        except Exception as e:
            logger.error(f"  ❌ {wp.company_name}: {e}")
            profiles.append(FinancialProfile(company_name=wp.company_name))
    return {"financial_profiles": profiles, "current_stage": "report_generation", "processing_log": state.processing_log + [f"[{datetime.now().strftime('%H:%M:%S')}] Financial analysis complete."]}


def report_generation_node(state: OrchestratorState) -> dict:
    logger.info("📝 Phase 3: Report Generation")
    cards = [CompetitorCard(company_name=wp.company_name, web_profile=wp, financial_profile=fp) for wp, fp in zip(state.web_profiles, state.financial_profiles)]
    subgraph = build_report_generation_subgraph()
    try:
        result = subgraph.invoke(ReportGenerationState(your_company=state.your_company, industry=state.industry, competitor_cards=cards))
        report = result.get("report") if isinstance(result, dict) else result.report
        if isinstance(report, dict):
            report = IntelligenceReport(**report)
        cards_out = result.get("competitor_cards", cards) if isinstance(result, dict) else result.competitor_cards
        if cards_out and isinstance(cards_out[0], dict):
            cards_out = [CompetitorCard(**c) for c in cards_out]
        return {"competitor_cards": cards_out or cards, "final_report": report, "current_stage": "complete", "processing_log": state.processing_log + [f"[{datetime.now().strftime('%H:%M:%S')}] Report generated."]}
    except Exception as e:
        logger.error(f"  ❌ Report generation failed: {e}")
        return {"competitor_cards": cards, "current_stage": "error", "errors": state.errors + [str(e)]}


def build_orchestrator_graph():
    graph = StateGraph(OrchestratorState)
    graph.add_node("init", init_node)
    graph.add_node("web_research", web_research_node)
    graph.add_node("financial_analysis", financial_analysis_node)
    graph.add_node("report_generation", report_generation_node)
    graph.add_edge(START, "init")
    graph.add_edge("init", "web_research")
    graph.add_edge("web_research", "financial_analysis")
    graph.add_edge("financial_analysis", "report_generation")
    graph.add_edge("report_generation", END)
    return graph.compile()


def run_intelligence_pipeline(your_company: str, competitors: list[str], industry: str) -> IntelligenceReport:
    graph = build_orchestrator_graph()
    result = graph.invoke(OrchestratorState(your_company=your_company, competitors=competitors, industry=industry))
    report = result.get("final_report") if isinstance(result, dict) else result.final_report
    if isinstance(report, dict):
        return IntelligenceReport(**report)
    return report
