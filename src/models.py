"""Data models for the competitor intelligence pipeline.

Each subgraph owns its own state shape. The parent graph maps data in/out.
This is the subgraph design principle: encapsulation via separate state models.
"""

from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Literal


# ═══════════════════════════════════════════════════════════════════════
# SUBGRAPH 1: Web Research
# ═══════════════════════════════════════════════════════════════════════

class NewsItem(BaseModel):
    title: str
    source: str = ""
    date: str = ""
    summary: str = ""
    sentiment: Literal["positive", "negative", "neutral"] = "neutral"
    relevance_score: float = Field(ge=0, le=10, default=5.0)


class ProductInfo(BaseModel):
    name: str
    category: str = ""
    description: str = ""
    target_market: str = ""
    competitive_advantage: str = ""


class CompetitorWebProfile(BaseModel):
    company_name: str
    industry: str = ""
    headquarters: str = ""
    founded: str = ""
    employee_count: str = ""
    description: str = ""
    recent_news: list[NewsItem] = Field(default_factory=list)
    key_products: list[ProductInfo] = Field(default_factory=list)
    leadership: list[str] = Field(default_factory=list)
    recent_moves: list[str] = Field(default_factory=list)
    web_presence_score: float = Field(ge=0, le=10, default=5.0)


class WebResearchState(BaseModel):
    """State for the web research subgraph."""
    company_name: str = ""
    industry: str = ""
    research_queries: list[str] = Field(default_factory=list)
    raw_findings: list[str] = Field(default_factory=list)
    profile: CompetitorWebProfile | None = None
    error: str = ""


# ═══════════════════════════════════════════════════════════════════════
# SUBGRAPH 2: Financial Analysis
# ═══════════════════════════════════════════════════════════════════════

class FinancialMetrics(BaseModel):
    revenue: str = ""
    revenue_growth_yoy: str = ""
    profit_margin: str = ""
    market_cap: str = ""
    pe_ratio: str = ""
    debt_to_equity: str = ""
    free_cash_flow: str = ""
    rd_spend: str = ""
    data_source: str = "simulated"


class MarketPosition(BaseModel):
    market_share_estimate: str = ""
    market_rank: str = ""
    total_addressable_market: str = ""
    growth_trajectory: Literal["accelerating", "stable", "decelerating", "declining"] = "stable"
    competitive_moat: list[str] = Field(default_factory=list)
    vulnerabilities: list[str] = Field(default_factory=list)


class FinancialProfile(BaseModel):
    company_name: str
    metrics: FinancialMetrics = Field(default_factory=FinancialMetrics)
    market_position: MarketPosition = Field(default_factory=MarketPosition)
    financial_health: Literal["strong", "healthy", "moderate", "weak", "critical"] = "moderate"
    investment_thesis: str = ""
    risks: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)


class FinancialAnalysisState(BaseModel):
    """State for the financial analysis subgraph."""
    company_name: str = ""
    industry: str = ""
    web_profile: CompetitorWebProfile | None = None
    financial_data: list[str] = Field(default_factory=list)
    profile: FinancialProfile | None = None
    error: str = ""


# ═══════════════════════════════════════════════════════════════════════
# SUBGRAPH 3: Report Generation
# ═══════════════════════════════════════════════════════════════════════

class CompetitorCard(BaseModel):
    company_name: str
    web_profile: CompetitorWebProfile
    financial_profile: FinancialProfile
    threat_level: Literal["low", "moderate", "significant", "high", "critical"] = "moderate"
    threat_score: float = Field(ge=0, le=100, default=50)
    strategic_implications: list[str] = Field(default_factory=list)


class IntelligenceReport(BaseModel):
    title: str = ""
    generated_at: str = ""
    your_company: str = ""
    industry: str = ""
    competitor_cards: list[CompetitorCard] = Field(default_factory=list)
    market_landscape_summary: str = ""
    key_threats: list[str] = Field(default_factory=list)
    strategic_recommendations: list[str] = Field(default_factory=list)
    executive_summary: str = ""
    markdown_report: str = ""


class ReportGenerationState(BaseModel):
    """State for the report generation subgraph."""
    your_company: str = ""
    industry: str = ""
    competitor_cards: list[CompetitorCard] = Field(default_factory=list)
    report: IntelligenceReport | None = None
    error: str = ""


# ═══════════════════════════════════════════════════════════════════════
# ORCHESTRATOR (Parent Graph)
# ═══════════════════════════════════════════════════════════════════════

class OrchestratorState(BaseModel):
    """Master state for the parent orchestrator graph.

    The orchestrator doesn't know subgraph internals.
    It passes data in, gets results out, moves to next stage.
    """
    your_company: str = ""
    competitors: list[str] = Field(default_factory=list)
    industry: str = ""
    current_stage: Literal[
        "init", "web_research", "financial_analysis",
        "report_generation", "complete", "error"
    ] = "init"
    web_profiles: list[CompetitorWebProfile] = Field(default_factory=list)
    financial_profiles: list[FinancialProfile] = Field(default_factory=list)
    competitor_cards: list[CompetitorCard] = Field(default_factory=list)
    final_report: IntelligenceReport | None = None
    processing_log: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
