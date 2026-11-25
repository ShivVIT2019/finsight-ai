"""
FinSight AI — LangGraph Pipeline (Nebius / OpenAI-compatible version)
Orchestrates Research Agent -> Risk Agent -> Synthesis using shared FinState.
LLM backbone: Nebius Token Factory via the openai SDK; agents call real
financial tools via manual function calling.
"""

import json
import os
import time
from datetime import date

from openai import OpenAI
from langgraph.graph import StateGraph, END

from graph.state import FinState
from agents.research_agent import run_research_agent
from agents.risk_agent import run_risk_agent


client = OpenAI(
    api_key=os.environ.get("NEBIUS_API_KEY", ""),
    base_url=os.environ.get("NEBIUS_BASE_URL", "https://api.studio.nebius.ai/v1"),
)
MODEL = os.environ.get("NEBIUS_MODEL", "openai/gpt-oss-120b")


def extract_symbol(state: FinState) -> dict:
    if state.get("symbol"):
        return {"symbol": state["symbol"]}
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": (
            "Extract the stock ticker symbol from this query. Return ONLY the "
            f"ticker, nothing else.\n\nQuery: {state['query']}"
        )}],
    )
    text = response.choices[0].message.content or ""
    extracted = "".join(c for c in text.strip().upper() if c.isalpha())
    return {"symbol": extracted or "SPY"}


def synthesize(state: FinState) -> dict:
    research = state.get("research_summary", "No research data available.")
    risk = state.get("risk_assessment", "No risk data available.")
    risk_metrics = state.get("risk_metrics", {})
    market_data = state.get("market_data", {}) or {}
    symbol = state["symbol"]
    prompt = f"""You are the Synthesis Agent. Today's date is {date.today().isoformat()}. Combine the research and risk analyses below into a final investment brief for {symbol}.

## Research Agent Output
{research}

## Risk Agent Output
{risk}

## Raw Risk Metrics
{json.dumps(risk_metrics, indent=2) if risk_metrics else 'N/A'}

## Raw Market Data
Price: ${market_data.get('current_price', 'N/A')}
PE: {market_data.get('pe_ratio', 'N/A')}
Sector: {market_data.get('sector', 'N/A')}

---

Write a unified investment brief with:
1. Executive Summary (2-3 sentences)
2. Key Findings (specific numbers)
3. Risk/Reward Assessment (integrate both agents)
4. Recommendation (Buy/Hold/Sell + confidence High/Medium/Low + time horizon)
5. Position Sizing Guidance (based on risk score)

Be direct and actionable. Target 300-400 words."""
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    final_text = response.choices[0].message.content or ""
    confidence = "Medium"
    lt = final_text.lower()
    if "high confidence" in lt or "strong buy" in lt:
        confidence = "High"
    elif "low confidence" in lt or "insufficient" in lt:
        confidence = "Low"
    return {"final_answer": final_text, "confidence": confidence}


def build_pipeline():
    graph = StateGraph(FinState)
    graph.add_node("extract_symbol", extract_symbol)
    graph.add_node("research", run_research_agent)
    graph.add_node("risk", run_risk_agent)
    graph.add_node("synthesize", synthesize)
    graph.set_entry_point("extract_symbol")
    graph.add_edge("extract_symbol", "research")
    graph.add_edge("research", "risk")
    graph.add_edge("risk", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


pipeline = build_pipeline()


def run_analysis(query: str, symbol: str = "") -> dict:
    start = time.time()
    initial_state: FinState = {
        "query": query, "symbol": symbol,
        "research_summary": None, "market_data": None,
        "financial_summary": None, "peer_comparison": None,
        "risk_metrics": None, "risk_assessment": None,
        "final_answer": None, "confidence": None,
        "processing_time_seconds": None, "model_used": None,
        "tools_called": [],
    }
    result = pipeline.invoke(initial_state)
    result["processing_time_seconds"] = round(time.time() - start, 2)
    return result
