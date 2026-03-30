"""Tests for Competitor Intelligence Pipeline.

Run: python -m pytest tests/ -v -m "not integration"
"""

import pytest
from src.models import (
    AnalysisRequest, CompetitorProfile, WebSource, CompetitorResearch,
    FinancialMetrics, CompetitivePosition, ReportSection, IntelligenceReport,
    WebResearchState, FinancialAnalysisState, ReportGenState, OrchestratorState,
)
from src.tools import (
    search_competitor_news, lookup_financials, analyze_competitive_position,
    search_company, get_financials, get_position, COMPANY_DATA,
)


class TestModels:
    def test_analysis_request(self):
        req = AnalysisRequest(
            target_company="Tesla",
            competitors=["Ford", "Rivian"],
            industry="EVs",
        )
        assert req.target_company == "Tesla"
        assert len(req.competitors) == 2

    def test_web_research_state_merge(self):
        """Annotated[list, operator.add] should work."""
        state = WebResearchState(
            request=AnalysisRequest(target_company="Tesla", competitors=["Ford"]),
        )
        assert state.competitor_research == []

    def test_orchestrator_state_serializable(self):
        state = OrchestratorState(
            request=AnalysisRequest(target_company="X", competitors=["Y"]),
            current_phase="init",
        )
        data = state.model_dump()
        restored = OrchestratorState(**data)
        assert restored.request.target_company == "X"

    def test_intelligence_report(self):
        report = IntelligenceReport(
            title="Test Report",
            target_company="Tesla",
            competitors_analyzed=["Ford"],
            sections=[ReportSection(title="Summary", content="Test", section_type="executive_summary")],
            key_findings=["Finding 1"],
            markdown_report="# Test",
        )
        assert len(report.sections) == 1
        assert report.markdown_report.startswith("#")

    def test_financial_metrics(self):
        m = FinancialMetrics(
            company="Tesla",
            revenue_estimate="$96.8B",
            revenue_growth="+19%",
            data_confidence="medium",
        )
        assert m.company == "Tesla"

    def test_competitive_position(self):
        p = CompetitivePosition(
            company="Ford",
            strengths=["Dealer network"],
            weaknesses=["EV transition"],
            pricing_tier="mid_market",
            growth_trajectory="steady",
        )
        assert p.pricing_tier == "mid_market"


class TestTools:
    def test_search_news(self):
        result = search_competitor_news.invoke({"company": "Tesla"})
        assert result["company"] == "Tesla"
        assert len(result["recent_news"]) >= 4

    def test_search_deterministic(self):
        r1 = search_competitor_news.invoke({"company": "Ford"})
        r2 = search_competitor_news.invoke({"company": "Ford"})
        assert r1 == r2

    def test_search_varies_by_company(self):
        r1 = search_competitor_news.invoke({"company": "Tesla"})
        r2 = search_competitor_news.invoke({"company": "BYD"})
        assert r1["company"] != r2["company"]

    def test_lookup_financials(self):
        result = lookup_financials.invoke({"company": "Tesla"})
        assert result["company"] == "Tesla"
        assert result["revenue_estimate"] != ""

    def test_lookup_unknown_company(self):
        result = lookup_financials.invoke({"company": "RandomStartupXYZ"})
        assert result["company"] == "RandomStartupXYZ"
        assert result["data_confidence"] == "low"

    def test_competitive_position_tool(self):
        result = analyze_competitive_position.invoke({"company": "Rivian"})
        assert result["company"] == "Rivian"
        assert len(result["strengths"]) > 0

    def test_wrapper_functions(self):
        research = search_company("Tesla")
        assert isinstance(research, CompetitorResearch)
        fin = get_financials("Tesla")
        assert isinstance(fin, FinancialMetrics)
        pos = get_position("Tesla")
        assert isinstance(pos, CompetitivePosition)

    def test_all_known_companies(self):
        for company in COMPANY_DATA:
            r = search_company(company)
            assert r.company == company
            f = get_financials(company)
            assert f.company == company


class TestIntegration:
    @pytest.mark.integration
    def test_web_research_subgraph(self):
        from src.subgraph_research import build_web_research_subgraph
        sg = build_web_research_subgraph()
        result = sg.invoke(WebResearchState(
            request=AnalysisRequest(target_company="Tesla", competitors=["Ford"])
        ))
        assert len(result.get("competitor_research", [])) >= 2

    @pytest.mark.integration
    def test_financial_subgraph(self):
        from src.subgraph_financial import build_financial_analysis_subgraph
        sg = build_financial_analysis_subgraph()
        result = sg.invoke(FinancialAnalysisState(
            request=AnalysisRequest(target_company="Tesla", competitors=["Ford"]),
        ))
        assert len(result.get("financial_metrics", [])) >= 2

    @pytest.mark.integration
    def test_full_pipeline(self):
        from src.agent import run_intelligence_pipeline
        report = run_intelligence_pipeline(
            target_company="Tesla",
            competitors=["Ford", "Rivian"],
            industry="Electric Vehicles",
        )
        assert isinstance(report, IntelligenceReport)
        assert len(report.sections) >= 3
        assert len(report.markdown_report) > 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-m", "not integration"])
