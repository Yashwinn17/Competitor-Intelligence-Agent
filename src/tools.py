"""Simulated research tools for competitive intelligence.

In production: Tavily/SerpAPI for web, Yahoo Finance/Alpha Vantage for
financials, Crunchbase/PitchBook for company intel, SEC EDGAR for filings.
"""

from __future__ import annotations
import hashlib
import random
from langchain_core.tools import tool


def _seed(company: str) -> random.Random:
    return random.Random(int(hashlib.md5(company.lower().encode()).hexdigest()[:8], 16))


COMPANY_DB = {
    "uber": {
        "full_name": "Uber Technologies", "industry": "ride-hailing / mobility",
        "hq": "San Francisco, CA", "founded": "2009", "employees": "~32,000",
        "description": "Global ride-hailing and delivery platform operating in 70+ countries.",
        "products": [
            {"name": "Uber Rides", "category": "ride-hailing", "target": "urban commuters"},
            {"name": "Uber Eats", "category": "food delivery", "target": "consumers"},
            {"name": "Uber Freight", "category": "logistics", "target": "shippers/carriers"},
        ],
        "leadership": ["Dara Khosrowshahi (CEO)", "Prashanth Mahendra-Rajah (CFO)"],
        "revenue": "$37.3B", "growth": "17%", "margin": "5.2%", "mcap": "$155B",
        "moat": ["Network effects", "Brand recognition", "Scale in 70+ countries"],
        "risks": ["Regulatory pressure", "Driver classification lawsuits", "Thin margins"],
    },
    "lyft": {
        "full_name": "Lyft, Inc.", "industry": "ride-hailing / mobility",
        "hq": "San Francisco, CA", "founded": "2012", "employees": "~4,000",
        "description": "US-focused ride-hailing platform with bike and scooter sharing.",
        "products": [
            {"name": "Lyft Rides", "category": "ride-hailing", "target": "US commuters"},
            {"name": "Lyft Bikes/Scooters", "category": "micromobility", "target": "urban short trips"},
        ],
        "leadership": ["David Risher (CEO)", "Erin Brewer (CFO)"],
        "revenue": "$4.4B", "growth": "8%", "margin": "1.8%", "mcap": "$7.2B",
        "moat": ["US market focus", "Rider loyalty", "Healthcare partnerships"],
        "risks": ["Single-market dependency", "Smaller scale vs Uber", "AV disruption"],
    },
    "tesla": {
        "full_name": "Tesla, Inc.", "industry": "electric vehicles / energy",
        "hq": "Austin, TX", "founded": "2003", "employees": "~140,000",
        "description": "Electric vehicle and clean energy company with autonomous driving ambitions.",
        "products": [
            {"name": "Model 3/Y", "category": "EVs", "target": "mass market"},
            {"name": "FSD", "category": "autonomous driving", "target": "Tesla owners"},
            {"name": "Megapack", "category": "energy storage", "target": "utility scale"},
        ],
        "leadership": ["Elon Musk (CEO)", "Vaibhav Taneja (CFO)"],
        "revenue": "$96.8B", "growth": "2%", "margin": "8.2%", "mcap": "$780B",
        "moat": ["Supercharger network", "Vertical integration", "Fleet data"],
        "risks": ["CEO distraction", "Margin compression", "Competition intensifying"],
    },
    "waymo": {
        "full_name": "Waymo LLC (Alphabet)", "industry": "autonomous vehicles",
        "hq": "Mountain View, CA", "founded": "2009", "employees": "~2,500",
        "description": "Alphabet subsidiary developing fully autonomous driving technology.",
        "products": [
            {"name": "Waymo One", "category": "robotaxi", "target": "urban riders"},
            {"name": "Waymo Driver", "category": "AV platform", "target": "fleet operators"},
        ],
        "leadership": ["Tekedra Mawakana (Co-CEO)", "Dmitri Dolgov (Co-CEO)"],
        "revenue": "~$1B (est.)", "growth": "200%+", "margin": "N/A (pre-profit)", "mcap": "N/A (Alphabet sub)",
        "moat": ["15+ years of AV data", "Alphabet backing", "Safety record"],
        "risks": ["Massive cash burn", "Scaling challenges", "Public trust"],
    },
    "rivian": {
        "full_name": "Rivian Automotive", "industry": "electric vehicles",
        "hq": "Irvine, CA", "founded": "2009", "employees": "~16,000",
        "description": "Electric adventure vehicle manufacturer with Amazon delivery van partnership.",
        "products": [
            {"name": "R1T", "category": "electric pickup", "target": "adventure/outdoor"},
            {"name": "R1S", "category": "electric SUV", "target": "family/adventure"},
            {"name": "R2", "category": "midsize EV", "target": "mass market (2026)"},
        ],
        "leadership": ["RJ Scaringe (CEO)", "Claire McDonough (CFO)"],
        "revenue": "$4.4B", "growth": "5%", "margin": "-40%", "mcap": "$14B",
        "moat": ["Amazon partnership", "Adventure brand positioning"],
        "risks": ["Cash burn rate", "Production scaling", "Competition from legacy OEMs"],
    },
    "grab": {
        "full_name": "Grab Holdings", "industry": "ride-hailing / superapp",
        "hq": "Singapore", "founded": "2012", "employees": "~8,500",
        "description": "Southeast Asian superapp offering ride-hailing, food delivery, and fintech.",
        "products": [
            {"name": "GrabRide", "category": "ride-hailing", "target": "SEA commuters"},
            {"name": "GrabFood", "category": "food delivery", "target": "SEA consumers"},
            {"name": "GrabPay", "category": "digital payments", "target": "unbanked/underbanked"},
        ],
        "leadership": ["Anthony Tan (CEO)", "Peter Oey (CFO)"],
        "revenue": "$2.8B", "growth": "18%", "margin": "-2%", "mcap": "$15B",
        "moat": ["SEA market dominance", "Superapp ecosystem", "Digital bank licenses"],
        "risks": ["Regulatory fragmentation", "GoTo competition", "Path to profitability"],
    },
}

# Backward-compatible export expected by the Streamlit app and older tests.
COMPANY_DATA = COMPANY_DB

DEFAULT_PROFILE = {
    "full_name": "", "industry": "technology", "hq": "Unknown", "founded": "Unknown",
    "employees": "Unknown", "description": "Technology company.",
    "products": [{"name": "Core Product", "category": "technology", "target": "enterprise"}],
    "leadership": ["CEO (Unknown)"],
    "revenue": "N/A", "growth": "N/A", "margin": "N/A", "mcap": "N/A",
    "moat": ["Proprietary technology"], "risks": ["Market competition"],
}


def _lookup(company_name: str) -> dict:
    key = company_name.lower().strip()
    db = COMPANY_DB.get(key)
    if db is None:
        for k, v in COMPANY_DB.items():
            if k in key or key in k:
                return v
    return db or {**DEFAULT_PROFILE, "full_name": company_name}


@tool
def search_company_info(company_name: str) -> dict:
    """Search for company information and recent news."""
    rng = _seed(company_name)
    db = _lookup(company_name)
    news_templates = [
        f"{db['full_name']} announces Q4 earnings {'beating' if rng.random() > 0.4 else 'missing'} expectations",
        f"{db['full_name']} expands operations to new markets",
        f"{db['full_name']} launches {'new product line' if rng.random() > 0.5 else 'strategic partnership'}",
        f"Analyst {'upgrades' if rng.random() > 0.45 else 'downgrades'} {db['full_name']} stock rating",
        f"{db['full_name']} faces {'regulatory scrutiny' if rng.random() > 0.5 else 'competitive pressure'}",
    ]
    return {
        "company_name": db["full_name"] or company_name,
        "industry": db["industry"], "headquarters": db["hq"],
        "founded": db["founded"], "employees": db["employees"],
        "description": db["description"], "products": db["products"],
        "leadership": db["leadership"],
        "recent_news": rng.sample(news_templates, 3),
        "recent_moves": [
            f"Invested in {rng.choice(['AI', 'autonomous tech', 'electrification', 'data platform'])}",
            f"{'Hired' if rng.random() > 0.5 else 'Lost'} key executive from competitor",
        ],
    }


@tool
def search_financial_data(company_name: str) -> dict:
    """Search for financial data about a company."""
    rng = _seed(company_name + "_fin")
    db = _lookup(company_name)
    return {
        "company_name": db["full_name"] or company_name,
        "revenue": db["revenue"], "revenue_growth_yoy": db["growth"],
        "profit_margin": db["margin"], "market_cap": db["mcap"],
        "pe_ratio": f"{rng.uniform(15, 80):.1f}" if db["margin"] != "N/A" else "N/A",
        "debt_to_equity": f"{rng.uniform(0.3, 2.5):.2f}",
        "free_cash_flow": f"${rng.uniform(-2, 8):.1f}B",
        "rd_spend": f"${rng.uniform(0.5, 5):.1f}B",
        "competitive_moat": db["moat"], "vulnerabilities": db["risks"],
        "market_share_estimate": f"{rng.uniform(5, 45):.0f}%",
    }


def get_company_info(name: str) -> dict:
    return search_company_info.invoke({"company_name": name})

def get_financial_data(name: str) -> dict:
    return search_financial_data.invoke({"company_name": name})
