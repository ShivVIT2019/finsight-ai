"""
FinSight AI — Research Agent (Nebius / OpenAI-compatible version)

Uses the openai SDK pointed at Nebius Token Factory with manual function calling
to fetch market data, financial summaries, and peer comparisons via the shared
financial tools.

The loop is explicit (not automatic function calling) so the agentic tool-use
pattern is visible: model proposes a tool_call -> we execute the real yfinance
tool -> we send the result back as a tool message -> repeat until the model
stops requesting tools.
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
    """Convert Claude-format tool schemas to OpenAI-format tool schemas."""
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
    f"You are the Research Agent in a multi-agent financial analysis system.\n"
    f"Today's date is {date.today().isoformat()}. Use this exact date whenever "
    f"you reference the analysis date; do not invent a date.\n"
    "Your job:\n"
    "1. Fetch real-time market data using get_market_data\n"
    "2. Pull financial summary (revenue, margins, cash flow) using get_financial_summary\n"
    "3. Compare against sector peers using compare_peers\n"
    "4. Synthesize everything into a structured research brief\n\n"
    "Call all three tools before writing your analysis. Use specific numbers "
    "from the tool results. Flag any missing data. Keep the brief data-rich, "
    "300-500 words."
)


def run_research_agent(state: dict) -> dict:
    start = time.time()
    symbol = state["symbol"]
    query = state["query"]

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Analyze {symbol}. User query: {query}\n\n"
                f"Use the available tools to gather market data, a financial summary, "
                f"and a peer comparison for {symbol}, then write your research brief."
            ),
        },
    ]

    tools_called = []
    market_data = None
    financial_summary = None
    peer_comparison = None
    final_text = ""

    max_iterations = 10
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
                if name == "get_market_data":
                    market_data = parsed
                elif name == "get_financial_summary":
                    financial_summary = parsed
                elif name == "compare_peers":
                    peer_comparison = parsed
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
        "research_summary": final_text,
        "market_data": market_data,
        "financial_summary": financial_summary,
        "peer_comparison": peer_comparison,
        "tools_called": tools_called,
        "processing_time_seconds": round(elapsed, 2),
        "model_used": MODEL,
    }
