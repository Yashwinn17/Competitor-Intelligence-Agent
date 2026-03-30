# 🕵️ Competitor Intelligence Pipeline

**Day 12 of 84 — Agentic AI Engineer Blueprint**

> Subgraphs changed how I think about agent architecture.

A LangGraph-powered competitive intelligence system using 3 modular subgraphs: web research, financial analysis, and report generation. Each subgraph is a self-contained LangGraph with its own state type — the orchestrator wires them together without coupling.

## 🎯 What This Demonstrates

| Concept | Implementation |
|---------|---------------|
| **Nested Subgraphs** | 3 independent LangGraphs composed into one pipeline |
| **Modular State Types** | Each subgraph has its own Pydantic state |
| **State Mapping** | Orchestrator maps data between subgraph boundaries |
| **Parallel + Sequential** | Research & financial subgraphs use Send(); report is sequential |
| **Black-Box Composition** | Subgraphs are invoked as compiled units |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR                          │
│                  (Main LangGraph)                        │
│                                                         │
│  ┌──────────────────────────────────────────────────┐   │
│  │ SUBGRAPH 1: Web Research                         │   │
│  │ dispatch → [research × N in parallel] → finalize │   │
│  │ State: WebResearchState                          │   │
│  └──────────────────┬───────────────────────────────┘   │
│                     │ competitor_research                │
│  ┌──────────────────┴───────────────────────────────┐   │
│  │ SUBGRAPH 2: Financial Analysis                   │   │
│  │ dispatch → [analyze × N in parallel] → compare   │   │
│  │ State: FinancialAnalysisState                    │   │
│  └──────────────────┬───────────────────────────────┘   │
│                     │ financial_metrics + positions      │
│  ┌──────────────────┴───────────────────────────────┐   │
│  │ SUBGRAPH 3: Report Generation                    │   │
│  │ exec_summary → competitor_profiles → compile_md  │   │
│  │ State: ReportGenState                            │   │
│  └──────────────────────────────────────────────────┘   │
│                                                         │
│  Output: IntelligenceReport (markdown)                  │
└─────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
competitor-intelligence-pipeline/
├── src/
│   ├── __init__.py
│   ├── models.py              ← All data models (shared + per-subgraph)
│   ├── llm_provider.py        ← Provider Factory (Ollama → Gemini)
│   ├── tools.py               ← Simulated APIs (search, financials, SWOT)
│   ├── prompts.py             ← Prompt templates per subgraph
│   ├── subgraph_research.py   ← Subgraph 1: Web Research
│   ├── subgraph_financial.py  ← Subgraph 2: Financial Analysis
│   ├── subgraph_report.py     ← Subgraph 3: Report Generation
│   └── agent.py               ← Main Orchestrator
├── tests/
│   └── test_pipeline.py
├── app.py                     ← Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🔑 Key Pattern: Subgraph Composition

```python
# Each subgraph is built independently
research_sg = build_web_research_subgraph()   # Returns compiled StateGraph
financial_sg = build_financial_analysis_subgraph()
report_sg = build_report_generation_subgraph()

# Orchestrator invokes each as a black box
def run_web_research(state: OrchestratorState) -> dict:
    sub_input = WebResearchState(request=state.request)  # Map state
    result = research_sg.invoke(sub_input)                # Black-box call
    return {"competitor_research": result["competitor_research"]}  # Map back
```

The orchestrator doesn't know what's inside each subgraph. It only knows:
- What state to pass in
- What output to extract

This means you can swap any subgraph without touching the others.

## 🔧 Tech Stack
Python, LangGraph, LangChain, Pydantic v2, Streamlit, Ollama, Gemini

---

*Part of the 84-Day Agentic AI Engineer Blueprint — building one AI agent per day.*
