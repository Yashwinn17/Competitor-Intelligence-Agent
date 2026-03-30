"""Subgraph 3: Report Generation

Self-contained LangGraph that takes research + financial data and
compiles a structured intelligence report with markdown output.

Three sequential nodes:
1. Executive summary + key findings
2. Individual competitor profiles
3. Final markdown compilation
"""

from __future__ import annotations
import json
import logging
from datetime import datetime

from langgraph.graph import StateGraph, START, END

from src.json_utils import parse_llm_json
from src.models import (
    ReportGenState, IntelligenceReport, ReportSection,
    CompetitorResearch, FinancialMetrics, CompetitivePosition,
)
from src.prompts import (
    EXECUTIVE_SUMMARY_PROMPT, COMPETITOR_SECTION_PROMPT,
    MARKET_OVERVIEW_PROMPT,
)
from src.llm_provider import get_llm

logger = logging.getLogger(__name__)


def _parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        lines = [l for l in text.split("\n") if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()
    return json.loads(text)


def _find_data(name: str, data_list: list, field: str = "company") -> object | None:
    """Find an item in a list by company name."""
    for item in data_list:
        if getattr(item, field, None) == name or (isinstance(item, dict) and item.get(field) == name):
            return item
    return None


# ─── Nodes ───────────────────────────────────────────────────────────

def generate_executive_summary(state: ReportGenState) -> dict:
    """Generate executive summary, key findings, and recommendations."""
    logger.info("📝 Generating executive summary...")

    try:
        llm = get_llm()
        chain = EXECUTIVE_SUMMARY_PROMPT | llm

        # Build research highlights
        highlights = []
        for r in state.research_data:
            highlights.append(f"{r.company}: {r.research_summary}")

        # Build financial comparison
        fin_compare = []
        for f in state.financial_data:
            fin_compare.append(f"{f.company}: Rev={f.revenue_estimate}, Growth={f.revenue_growth}")

        # Build positions summary
        pos_summary = []
        for p in state.competitive_positions:
            pos_summary.append(f"{p.company}: {p.pricing_tier} tier, {p.growth_trajectory} growth, "
                              f"strengths={p.strengths[:2]}")

        response = chain.invoke({
            "target_company": state.request.target_company,
            "industry": state.request.industry,
            "competitors": ", ".join(state.request.competitors),
            "research_highlights": "\n".join(highlights),
            "financial_comparison": "\n".join(fin_compare),
            "positions_summary": "\n".join(pos_summary),
        })

        summary_data = parse_llm_json(response.content)

        report = IntelligenceReport(
            title=f"Competitive Intelligence Report: {state.request.target_company}",
            generated_at=datetime.now().isoformat(),
            target_company=state.request.target_company,
            competitors_analyzed=state.request.competitors,
            key_findings=summary_data.get("key_findings", []),
            strategic_recommendations=summary_data.get("strategic_recommendations", []),
            risk_alerts=summary_data.get("risk_alerts", []),
        )

        # Add executive summary section
        report.sections.append(ReportSection(
            title="Executive Summary",
            content=summary_data.get("executive_summary", "Analysis complete."),
            section_type="executive_summary",
        ))

        logger.info(f"  ✅ Executive summary: {len(report.key_findings)} findings, "
                     f"{len(report.strategic_recommendations)} recommendations")

        return {"report": report}

    except Exception as e:
        logger.error(f"  ❌ Executive summary failed: {e}")
        report = IntelligenceReport(
            title=f"Competitive Intelligence Report: {state.request.target_company}",
            generated_at=datetime.now().isoformat(),
            target_company=state.request.target_company,
            competitors_analyzed=state.request.competitors,
            key_findings=["Report generation encountered errors — review raw data."],
        )
        report.sections.append(ReportSection(
            title="Executive Summary",
            content="Automated analysis encountered errors. Please review the raw data sections below.",
            section_type="executive_summary",
        ))
        return {"report": report}


def generate_competitor_profiles(state: ReportGenState) -> dict:
    """Generate individual competitor profile sections."""
    report = state.report
    all_companies = [state.request.target_company] + state.request.competitors

    logger.info(f"📝 Generating {len(all_companies)} competitor profiles...")

    # Market overview first
    try:
        llm = get_llm()
        overview_chain = MARKET_OVERVIEW_PROMPT | llm

        fin_summary = "\n".join([
            f"{f.company}: {f.revenue_estimate} revenue, {f.revenue_growth} growth"
            for f in state.financial_data
        ])

        overview_resp = overview_chain.invoke({
            "industry": state.request.industry,
            "companies": ", ".join(all_companies),
            "financial_summary": fin_summary,
            "dynamics": f"{len(all_companies)} major players competing across "
                       f"{state.request.industry} with varying growth trajectories",
        })
        overview_data = parse_llm_json(overview_resp.content)
        report.sections.append(ReportSection(
            title="Market Overview",
            content=overview_data.get("market_overview_markdown", "Market analysis in progress."),
            section_type="market_overview",
        ))
    except Exception as e:
        logger.warning(f"  Market overview failed: {e}")
        report.sections.append(ReportSection(
            title="Market Overview",
            content=f"The {state.request.industry} industry includes {len(all_companies)} key players analyzed in this report.",
            section_type="market_overview",
        ))

    # Individual competitor profiles
    llm = get_llm()
    profile_chain = COMPETITOR_SECTION_PROMPT | llm

    for company in all_companies:
        try:
            research = _find_data(company, state.research_data)
            financial = _find_data(company, state.financial_data)
            position = _find_data(company, state.competitive_positions)

            response = profile_chain.invoke({
                "company": company,
                "research_data": json.dumps(research.model_dump() if research else {}, indent=2),
                "financial_data": json.dumps(financial.model_dump() if financial else {}, indent=2),
                "position_data": json.dumps(position.model_dump() if position else {}, indent=2),
            })

            profile_data = parse_llm_json(response.content)
            report.sections.append(ReportSection(
                title=f"Competitor Profile: {company}",
                content=profile_data.get("profile_markdown", f"## {company}\n\nProfile data available."),
                section_type="competitor_profile",
            ))
            logger.info(f"  ✅ Profile generated: {company}")

        except Exception as e:
            logger.warning(f"  ⚠️ Profile failed for {company}: {e}")
            # Fallback: build from raw data
            sections_md = f"## {company}\n\n"
            if research:
                sections_md += f"**Recent News:** {', '.join(research.recent_news[:3])}\n\n"
            if financial:
                sections_md += (f"**Financials:** Revenue: {financial.revenue_estimate}, "
                               f"Growth: {financial.revenue_growth}, Market Cap: {financial.market_cap}\n\n")
            if position:
                sections_md += f"**Strengths:** {', '.join(position.strengths[:3])}\n\n"
                sections_md += f"**Weaknesses:** {', '.join(position.weaknesses[:3])}\n\n"

            report.sections.append(ReportSection(
                title=f"Competitor Profile: {company}",
                content=sections_md,
                section_type="competitor_profile",
            ))

    return {"report": report}


def compile_markdown(state: ReportGenState) -> dict:
    """Compile all sections into a final markdown report."""
    report = state.report
    logger.info("📄 Compiling final markdown report...")

    md_parts = []

    # Title
    md_parts.append(f"# {report.title}\n")
    md_parts.append(f"*Generated: {report.generated_at}*\n")
    md_parts.append(f"*Target Company: {report.target_company}*\n")
    md_parts.append(f"*Competitors: {', '.join(report.competitors_analyzed)}*\n")
    md_parts.append("---\n")

    # Table of contents
    md_parts.append("## Table of Contents\n")
    for i, section in enumerate(report.sections, 1):
        anchor = section.title.lower().replace(" ", "-").replace(":", "")
        md_parts.append(f"{i}. [{section.title}](#{anchor})")
    md_parts.append(f"{len(report.sections) + 1}. [Key Findings](#key-findings)")
    md_parts.append(f"{len(report.sections) + 2}. [Strategic Recommendations](#strategic-recommendations)")
    md_parts.append(f"{len(report.sections) + 3}. [Risk Alerts](#risk-alerts)")
    md_parts.append("\n---\n")

    # Sections
    for section in report.sections:
        md_parts.append(f"\n## {section.title}\n")
        md_parts.append(section.content)
        md_parts.append("")

    # Key Findings
    md_parts.append("\n## Key Findings\n")
    for i, finding in enumerate(report.key_findings, 1):
        md_parts.append(f"{i}. {finding}")
    md_parts.append("")

    # Strategic Recommendations
    md_parts.append("\n## Strategic Recommendations\n")
    for i, rec in enumerate(report.strategic_recommendations, 1):
        md_parts.append(f"{i}. {rec}")
    md_parts.append("")

    # Risk Alerts
    md_parts.append("\n## Risk Alerts\n")
    for alert in report.risk_alerts:
        md_parts.append(f"⚠️ {alert}")
    md_parts.append("")

    # Footer
    md_parts.append("\n---\n")
    md_parts.append("*Report generated by Competitor Intelligence Pipeline — "
                    "Day 12/84 Agentic AI Blueprint*\n")

    report.markdown_report = "\n".join(md_parts)

    logger.info(f"  ✅ Report compiled: {len(report.sections)} sections, "
                 f"{len(report.markdown_report)} chars")

    return {
        "report": report,
        "generation_complete": True,
    }


# ─── Build Subgraph ──────────────────────────────────────────────────

def build_report_generation_subgraph() -> StateGraph:
    """Build the report generation subgraph.

    Flow: executive_summary → competitor_profiles → compile_markdown
    """
    graph = StateGraph(ReportGenState)

    graph.add_node("executive_summary", generate_executive_summary)
    graph.add_node("competitor_profiles", generate_competitor_profiles)
    graph.add_node("compile_markdown", compile_markdown)

    graph.add_edge(START, "executive_summary")
    graph.add_edge("executive_summary", "competitor_profiles")
    graph.add_edge("competitor_profiles", "compile_markdown")
    graph.add_edge("compile_markdown", END)

    return graph.compile()
