"""Streamlit dashboard for Competitor Intelligence Pipeline.

Run: streamlit run app.py
"""

import logging
import os
import time

import streamlit as st

from src.agent import run_intelligence_pipeline
from src.models import IntelligenceReport
from src.tools import COMPANY_DATA

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")


st.set_page_config(
    page_title="Competitor Intelligence Pipeline",
    page_icon=":male-detective:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .stApp { background-color: #0e1117; }
    .phase-badge {
        display: inline-block;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.82em;
        font-weight: 600;
    }
    .phase-complete { background: rgba(0,204,150,0.15); color: #00cc96; border: 1px solid #00cc96; }
    .phase-active { background: rgba(99,102,241,0.15); color: #818cf8; border: 1px solid #818cf8; }
    .phase-pending { background: rgba(100,100,100,0.15); color: #888; border: 1px solid #555; }
</style>
""",
    unsafe_allow_html=True,
)


def render_phases(current: str) -> None:
    phases = [
        ("web_research", "Web Research"),
        ("financial_analysis", "Financial Analysis"),
        ("report_generation", "Report Generation"),
        ("complete", "Complete"),
    ]
    order = [phase[0] for phase in phases]
    idx = order.index(current) if current in order else -1
    cols = st.columns(len(phases))
    for i, (_, label) in enumerate(phases):
        with cols[i]:
            if i < idx:
                st.markdown(
                    f'<div class="phase-badge phase-complete">{label}</div>',
                    unsafe_allow_html=True,
                )
            elif i == idx:
                st.markdown(
                    f'<div class="phase-badge phase-active">{label}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="phase-badge phase-pending">{label}</div>',
                    unsafe_allow_html=True,
                )


st.sidebar.title("Configuration")

provider = st.sidebar.selectbox(
    "LLM Provider",
    ["ollama", "gemini"],
    index=0,
)

if provider == "ollama":
    ollama_model = st.sidebar.text_input(
        "Ollama Model",
        value=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
    )
else:
    gemini_model = st.sidebar.text_input(
        "Gemini Model",
        value=os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview"),
    )

available = list(COMPANY_DATA.keys())
target = st.sidebar.selectbox("Target Company", available, index=0)
competitors = st.sidebar.multiselect(
    "Competitors",
    [company for company in available if company != target],
    default=[company for company in available if company != target][:3],
)
industry = st.sidebar.text_input("Industry", value="Electric Vehicles / Automotive")

custom_competitor = st.sidebar.text_input("Add Custom Competitor", placeholder="e.g. Nio")
if custom_competitor and custom_competitor not in competitors:
    competitors.append(custom_competitor)

st.sidebar.divider()
st.sidebar.markdown("### Architecture")
st.sidebar.markdown(
    """
**3 Nested Subgraphs:**
1. Web Research
2. Financial Analysis
3. Report Generation

Each subgraph is a self-contained LangGraph with its own state type.
"""
)

st.title("Competitor Intelligence Pipeline")
st.markdown("*Modular subgraph architecture: 3 self-contained agents orchestrated into one pipeline*")

if len(competitors) < 1:
    st.warning("Select at least 1 competitor.")
    st.stop()

if st.button("Run Intelligence Pipeline", type="primary", use_container_width=True):
    with st.status("Running competitor intelligence pipeline...", expanded=True) as status:
        os.environ["LLM_PROVIDER"] = provider
        os.environ["LLM_STRICT_PROVIDER"] = "1"
        if provider == "ollama":
            os.environ["OLLAMA_MODEL"] = ollama_model
            selected_model = ollama_model
        else:
            os.environ["GEMINI_MODEL"] = gemini_model
            selected_model = gemini_model

        st.write(f"Provider: {provider}")
        st.write(f"Model: {selected_model}")
        st.write(f"Target: {target}")
        st.write(f"Competitors: {', '.join(competitors)}")
        st.write("---")
        st.write("Phase 1: Web Research...")
        start = time.time()

        try:
            report = run_intelligence_pipeline(
                your_company=target,
                competitors=competitors,
                industry=industry,
            )
            elapsed = time.time() - start
            st.session_state["report"] = report
            st.session_state["elapsed"] = elapsed
            status.update(label=f"Pipeline complete ({elapsed:.1f}s)", state="complete")
        except Exception as exc:
            status.update(label="Pipeline failed", state="error")
            st.error(str(exc))
            if provider == "ollama":
                st.info("Make sure Ollama is running and the selected model is available.")
            else:
                st.info("Make sure your Gemini API key is set and the selected model name is valid.")
            st.stop()

if "report" not in st.session_state:
    st.info("Configure your analysis and click Run to begin.")
    st.markdown("### How It Works")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("#### Subgraph 1: Research")
        st.markdown("Web research builds a profile for each competitor.")
    with col2:
        st.markdown("#### Subgraph 2: Financial")
        st.markdown("Financial analysis estimates company health and market position.")
    with col3:
        st.markdown("#### Subgraph 3: Report")
        st.markdown("Threat assessment and report generation combine the findings.")
    st.stop()

report: IntelligenceReport = st.session_state["report"]
elapsed = st.session_state.get("elapsed", 0.0)

st.markdown("---")
render_phases("complete")
st.markdown("---")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Target", report.your_company)
with col2:
    st.metric("Competitors", len(report.competitor_cards))
with col3:
    st.metric("Threats", len(report.key_threats))
with col4:
    st.metric("Analysis Time", f"{elapsed:.1f}s")

if report.executive_summary:
    st.markdown("### Executive Summary")
    st.markdown(report.executive_summary)

if report.market_landscape_summary:
    st.markdown("### Market Landscape")
    st.markdown(report.market_landscape_summary)

if report.key_threats:
    st.markdown("### Key Threats")
    for i, threat in enumerate(report.key_threats, 1):
        st.markdown(f"**{i}.** {threat}")

if report.strategic_recommendations:
    st.markdown("### Strategic Recommendations")
    for i, recommendation in enumerate(report.strategic_recommendations, 1):
        st.success(f"**{i}.** {recommendation}")

if report.competitor_cards:
    st.markdown("---")
    st.markdown("### Competitor Analysis")
    for card in sorted(report.competitor_cards, key=lambda item: item.threat_score, reverse=True):
        with st.expander(f"{card.company_name} | Threat: {card.threat_level.title()} ({card.threat_score}/100)"):
            st.markdown(card.web_profile.description or "No company overview available.")
            st.markdown(
                f"**HQ:** {card.web_profile.headquarters or 'Unknown'}  \n"
                f"**Founded:** {card.web_profile.founded or 'Unknown'}  \n"
                f"**Employees:** {card.web_profile.employee_count or 'Unknown'}"
            )
            st.markdown(
                f"**Revenue:** {card.financial_profile.metrics.revenue or 'N/A'}  \n"
                f"**Growth YoY:** {card.financial_profile.metrics.revenue_growth_yoy or 'N/A'}  \n"
                f"**Market Cap:** {card.financial_profile.metrics.market_cap or 'N/A'}  \n"
                f"**Financial Health:** {card.financial_profile.financial_health or 'N/A'}"
            )
            if card.web_profile.key_products:
                st.markdown("**Key Products**")
                for product in card.web_profile.key_products:
                    st.markdown(f"- {product.name} ({product.category})")
            if card.strategic_implications:
                st.markdown("**Strategic Implications**")
                for item in card.strategic_implications:
                    st.markdown(f"- {item}")

st.markdown("---")
st.markdown("### Full Intelligence Report")

tab1, tab2 = st.tabs(["Rendered", "Raw Markdown"])
with tab1:
    if report.markdown_report:
        st.markdown(report.markdown_report)
    else:
        st.info("Markdown report not generated.")

with tab2:
    if report.markdown_report:
        st.code(report.markdown_report, language="markdown")
    else:
        st.info("Markdown report not generated.")

if report.markdown_report:
    st.download_button(
        "Download Report (Markdown)",
        data=report.markdown_report,
        file_name=f"competitive_intelligence_{report.your_company.lower().replace(' ', '_')}.md",
        mime="text/markdown",
    )

st.markdown("---")
st.markdown(
    "<center><sub>Day 12 of 84 | LangGraph Subgraphs & Modular Agent Composition</sub></center>",
    unsafe_allow_html=True,
)
