"""
FinSight AI — Risk Agent (Nebius / OpenAI-compatible version)

Uses the openai SDK pointed at Nebius Token Factory with manual function
calling to compute risk metrics and produce a structured risk assessment.
"""

import json
import os
import time
from datetime import date

from openai import OpenAI

from agents.mcp_tools import FINANCIAL_TOOLS, execute_tool


client = OpenAI(
    api_key=os.environ.get("NEBIUS_API_KEY", ""),
    base_url=os.environ.get("NEBIUS_BASE_URL", "https://api.studio.nebius.ai/v1"),
)
MODEL = os.environ.get("NEBIUS_MODEL", "openai/gpt-oss-120b")


def _to_openai_tools(claude_tools):
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in claude_tools
    ]


_OPENAI_TOOLS = _to_openai_tools(FINANCIAL_TOOLS)



_SYSTEM_PROMPT = (
    f"You are the Risk Agent in a multi-agent financial analysis system.\n"
    f"Today's date is {date.today().isoformat()}. Use this exact date whenever "
    f"you reference the analysis date; do not invent a date.\n"
    "Your job:\n"
    "1. Calculate risk metrics using calculate_risk_metrics\n"
    "2. Optionally fetch market data using get_market_data for price context\n"
    "3. Produce a structured risk assessment\n\n"
    "Include: risk tier (Conservative/Moderate/Aggressive/Speculative), key risk "
    "factors (volatility, drawdown, beta), comparison to SPY, position-sizing "
    "guidance based on the risk score, and specific downside scenarios with "
    "estimated loss ranges. Be quantitative — use the actual numbers from your "
    "tool calls. 200-400 words."
)


def run_risk_agent(state: dict) -> dict:
    start = time.time()
    symbol = state["symbol"]
    query = state["query"]

    research_context = ""
    if state.get("research_summary"):
        research_context = (
            f"\n\nThe Research Agent already gathered this context:\n"
            f"{state['research_summary'][:1000]}"
        )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Assess the risk profile of {symbol}. User query: {query}\n\n"
                f"Use calculate_risk_metrics to get quantitative risk data, then write "
                f"your risk assessment.{research_context}"
            ),
        },
    ]

    tools_called = []
    risk_metrics = None
    final_text = ""

    max_iterations = 8
    for _ in range(max_iterations):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=_OPENAI_TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message
        messages.append(
            {
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in (msg.tool_calls or [])],
            }
        )

        tcalls = msg.tool_calls or []
        if not tcalls:
            final_text = msg.content or ""
            break

        for tc in tcalls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            tools_called.append({"tool": name, "input": args})

            result = execute_tool(name, args)
            try:
                parsed = json.loads(result)
                if name == "calculate_risk_metrics":
                    risk_metrics = parsed
            except (json.JSONDecodeError, TypeError):
                parsed = {"raw": result}

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(parsed) if isinstance(parsed, (dict, list)) else str(parsed),
                }
            )

    elapsed = time.time() - start

    return {
        "risk_metrics": risk_metrics,
        "risk_assessment": final_text,
        "tools_called": tools_called,
        "processing_time_seconds": round(
            (state.get("processing_time_seconds") or 0) + elapsed, 2
        ),
    }
