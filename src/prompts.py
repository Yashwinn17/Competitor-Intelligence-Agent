"""Prompt templates for each subgraph's LLM calls."""

from langchain_core.prompts import ChatPromptTemplate

# ─── Subgraph 1: Web Research ────────────────────────────────────────

WEB_PROFILE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a competitive intelligence analyst. Given raw research data about
a competitor, synthesize a structured web profile.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "description": "<2-3 sentence company description>",
    "key_products": [
        {{"name": "<product>", "category": "<cat>", "description": "<1 sentence>", "target_market": "<who>", "competitive_advantage": "<why>"}}
    ],
    "recent_moves": ["<strategic move 1>", "<strategic move 2>"],
    "web_presence_score": <1-10 float based on news volume and recency>
}}"""),
    ("human", """Synthesize a web profile for {company_name} in {industry}:

Raw research data:
{raw_data}

Respond with ONLY the JSON object."""),
])

# ─── Subgraph 2: Financial Analysis ──────────────────────────────────

FINANCIAL_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a financial analyst specializing in competitive intelligence.
Given financial data and a web profile, produce a financial assessment.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "financial_health": "<strong/healthy/moderate/weak/critical>",
    "growth_trajectory": "<accelerating/stable/decelerating/declining>",
    "investment_thesis": "<2 sentence investment thesis>",
    "risks": ["<risk 1>", "<risk 2>", "<risk 3>"],
    "opportunities": ["<opportunity 1>", "<opportunity 2>"],
    "market_rank": "<estimated rank in industry>"
}}"""),
    ("human", """Financial analysis for {company_name} in {industry}:

Financial Data:
{financial_data}

Company Profile:
{company_profile}

Respond with ONLY the JSON object."""),
])

# ─── Subgraph 3: Report Generation ──────────────────────────────────

THREAT_ASSESSMENT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a strategy consultant assessing competitive threats.
Given a competitor's full profile, assess the threat level to the client company.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "threat_level": "<low/moderate/significant/high/critical>",
    "threat_score": <0-100 float>,
    "strategic_implications": [
        "<implication 1>",
        "<implication 2>",
        "<implication 3>"
    ]
}}"""),
    ("human", """Assess the competitive threat of {competitor} to {your_company} in {industry}:

Web Profile:
{web_summary}

Financial Profile:
{financial_summary}

Respond with ONLY the JSON object."""),
])

EXECUTIVE_REPORT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a senior strategy consultant writing an executive competitive
intelligence brief. Given all competitor cards, write the strategic overview.

Respond in EXACTLY this JSON format (no markdown, no extra text):
{{
    "market_landscape_summary": "<3-4 sentence market landscape overview>",
    "key_threats": ["<threat 1>", "<threat 2>", "<threat 3>"],
    "strategic_recommendations": [
        "<recommendation 1>",
        "<recommendation 2>",
        "<recommendation 3>",
        "<recommendation 4>"
    ],
    "executive_summary": "<3-4 sentence executive summary>"
}}"""),
    ("human", """Write the executive summary for {your_company}'s competitive intelligence report in {industry}.

Competitors analyzed:
{competitor_summaries}

Respond with ONLY the JSON object."""),
])
