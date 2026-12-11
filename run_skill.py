import os
import json
import time
import requests
import yfinance as yf

SKILL_ID = "skl_5819ac254d9e4f6e9ca2ce3a4a8ff150"
BASE_URL = "https://inferenceindex-skills-25534459979.us-east4.run.app"
API_KEY = os.environ["INFERENCEINDEX_API_KEY"]

with open(".inferenceindex/skills/produce-investment-brief.tools.json") as f:
    TOOLS = json.load(f)


def execute_tool(name, args):
    """Call the real yfinance tool and return a dict."""
    ticker = args.get("ticker", "").upper()
    if not ticker:
        return {"error": "no ticker"}
    try:
        t = yf.Ticker(ticker)
        info = t.info
        if name == "get_market_data":
            return {
                "ticker": ticker,
                "current_price": info.get("currentPrice"),
                "trailing_pe": info.get("trailingPE"),
                "forward_pe": info.get("forwardPE"),
                "beta": info.get("beta"),
                "fifty_two_week_high": info.get("fiftyTwoWeekHigh"),
                "fifty_two_week_low": info.get("fiftyTwoWeekLow"),
                "sector": info.get("sector"),
                "industry": info.get("industry"),
            }
        elif name == "get_financial_summary":
            return {
                "ticker": ticker,
                "revenue": info.get("totalRevenue"),
                "net_income": info.get("netIncomeToCommon"),
                "gross_margin": info.get("grossMargins"),
                "operating_margin": info.get("operatingMargins"),
                "cash": info.get("totalCash"),
                "debt": info.get("totalDebt"),
                "debt_to_equity": info.get("debtToEquity"),
                "current_ratio": info.get("currentRatio"),
            }
        elif name == "compare_peers":
            peers = info.get("recommendedSymbols", [])[:4] or []
            peer_data = []
            for p in peers:
                try:
                    pt = yf.Ticker(p).info
                    peer_data.append({"ticker": p, "price": pt.get("currentPrice"), "pe": pt.get("trailingPE"), "revenue": pt.get("totalRevenue")})
                except Exception:
                    pass
            return {"ticker": ticker, "peers": peer_data}
        elif name == "calculate_risk_metrics":
            import numpy as np
            hist = t.history(period="1y")
            if hist.empty:
                return {"ticker": ticker, "error": "no history"}
            returns = hist["Close"].pct_change().dropna()
            vol = float(returns.std() * (252 ** 0.5))
            sharpe = float((returns.mean() * 252 - 0.05) / vol) if vol > 0 else 0
            drawdown = float(((hist["Close"] / hist["Close"].cummax()) - 1).min())
            risk_score = min(100, int(vol * 200))
            tier = "Conservative" if risk_score < 30 else "Moderate" if risk_score < 60 else "Aggressive"
            return {
                "ticker": ticker,
                "volatility": vol,
                "sharpe_ratio": sharpe,
                "max_drawdown": drawdown,
                "risk_score": risk_score,
                "risk_tier": tier,
            }
        else:
            return {"error": f"unknown tool: {name}"}
    except Exception as e:
        return {"error": str(e)}


def run(ticker):
    """Run the full skill loop for one ticker. Returns metrics."""
    request = f"Should I invest in {ticker} right now?"
    history = []
    total_cost = 0.0
    tool_calls = 0
    escalations = 0  # when by != compiled model

    t0 = time.time()
    for step in range(20):  # cap iterations
        r = requests.post(
            f"{BASE_URL}/v1/skills/next",
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            json={"skill_id": SKILL_ID, "request": request, "tools": TOOLS, "history": history},
        )
        data = r.json()
        total_cost += data.get("usage", {}).get("chargedUsd", 0) or 0
        by = data.get("by", "")
        if by not in ("jev", "", None):  # compiled model is "jev", LLM is other
            escalations += 1
        kind = data.get("kind")

        if kind == "call":
            name, args = data["tool"], data.get("args", {})
            result = execute_tool(name, args)
            history.append({"tool": name, "args": args, "result": result, "by": by})
            tool_calls += 1
        elif kind == "calls":
            for i, c in enumerate(data["calls"]):
                name, args = c["tool"], c.get("args", {})
                result = execute_tool(name, args)
                entry = {"tool": name, "args": args, "result": result, "by": by}
                if i > 0:
                    entry["fanned"] = True
                history.append(entry)
                tool_calls += 1
        elif kind == "not_called":
            history.append(data.get("entry", {}))
        elif kind == "write":
            # This would normally call your Nebius LLM to write fields
            # For this test, we stub it as an escalation
            escalations += 1
            print(f"    [STEP {step}] WRITE escalation: {data.get('step')} fields={data.get('fields')}")
            history.append({"tool": data.get("tool", "write"), "args": data.get("args", {}), "result": {"stubbed": True}, "by": "caller"})
        elif kind == "finish":
            break
        else:
            print(f"    [STEP {step}] Unknown kind: {kind}")
            break

    latency = time.time() - t0
    return {"ticker": ticker, "cost_usd": total_cost, "tool_calls": tool_calls, "escalations": escalations, "latency_s": round(latency, 2), "steps": step + 1}


if __name__ == "__main__":
    # Test with AAPL first
    result = run("AAPL")
    print(json.dumps(result, indent=2))
