import os
import json
import time
import statistics
import requests
import yfinance as yf

SKILL_ID = "skl_5819ac254d9e4f6e9ca2ce3a4a8ff150"
BASE_URL = "https://inferenceindex-skills-25534459979.us-east4.run.app"
API_KEY = os.environ["INFERENCEINDEX_API_KEY"]

with open(".inferenceindex/skills/produce-investment-brief.tools.json") as f:
    TOOLS = json.load(f)

# 20 varied inputs covering edge cases
INPUTS = [
    "AAPL", "NVDA", "MSFT", "GOOGL", "META",
    "TSLA", "AMZN", "AMD", "CRWD", "ROKU",
    "Apple", "Tesla", "Microsoft",
    "TSM", "BABA",
    "SPY", "QQQ", "BTC-USD",
    "Aple",
    "VSEC",
]


def execute_tool(name, args):
    ticker = args.get("ticker", "").upper()
    if not ticker:
        return {"error": "no ticker"}
    try:
        t = yf.Ticker(ticker)
        info = t.info
        if name == "get_market_data":
            return {"ticker": ticker, "current_price": info.get("currentPrice"), "trailing_pe": info.get("trailingPE"), "beta": info.get("beta"), "sector": info.get("sector")}
        elif name == "get_financial_summary":
            return {"ticker": ticker, "revenue": info.get("totalRevenue"), "net_income": info.get("netIncomeToCommon"), "gross_margin": info.get("grossMargins")}
        elif name == "compare_peers":
            peers = info.get("recommendedSymbols", [])[:4]
            return {"ticker": ticker, "peers": peers}
        elif name == "calculate_risk_metrics":
            hist = t.history(period="1y")
            if hist.empty:
                return {"ticker": ticker, "error": "no history"}
            returns = hist["Close"].pct_change().dropna()
            vol = float(returns.std() * (252 ** 0.5))
            sharpe = float((returns.mean() * 252 - 0.05) / vol) if vol > 0 else 0
            drawdown = float(((hist["Close"] / hist["Close"].cummax()) - 1).min())
            risk_score = min(100, int(vol * 200))
            return {"ticker": ticker, "volatility": vol, "sharpe_ratio": sharpe, "max_drawdown": drawdown, "risk_score": risk_score}
        else:
            return {"error": f"unknown tool: {name}"}
    except Exception as e:
        return {"error": str(e)}


def run(ticker):
    request = f"Should I invest in {ticker} right now?"
    history = []
    total_cost = 0.0
    tool_calls = 0
    escalations = 0

    t0 = time.time()
    for step in range(20):
        r = requests.post(
            f"{BASE_URL}/v1/skills/next",
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
            json={"skill_id": SKILL_ID, "request": request, "tools": TOOLS, "history": history},
        )
        if r.status_code != 200:
            return {"ticker": ticker, "error": f"status {r.status_code}", "cost_usd": total_cost}
        data = r.json()
        total_cost += data.get("usage", {}).get("chargedUsd", 0) or 0
        by = data.get("by", "")
        if by not in ("jev", "", None):
            escalations += 1
        kind = data.get("kind")
        if kind == "call":
            result = execute_tool(data["tool"], data.get("args", {}))
            history.append({"tool": data["tool"], "args": data.get("args", {}), "result": result, "by": by})
            tool_calls += 1
        elif kind == "calls":
            for i, c in enumerate(data["calls"]):
                result = execute_tool(c["tool"], c.get("args", {}))
                entry = {"tool": c["tool"], "args": c.get("args", {}), "result": result, "by": by}
                if i > 0:
                    entry["fanned"] = True
                history.append(entry)
                tool_calls += 1
        elif kind == "not_called":
            history.append(data.get("entry", {}))
        elif kind == "write":
            escalations += 1
            history.append({"tool": data.get("tool", "write"), "args": data.get("args", {}), "result": {"stubbed": True}, "by": "caller"})
        elif kind == "finish":
            break
        else:
            break

    return {"ticker": ticker, "cost_usd": round(total_cost, 6), "tool_calls": tool_calls, "escalations": escalations, "latency_s": round(time.time() - t0, 2), "steps": step + 1}


if __name__ == "__main__":
    results = []
    print(f"Running {len(INPUTS)} inputs...\n")
    for i, inp in enumerate(INPUTS, 1):
        print(f"[{i}/{len(INPUTS)}] {inp}...", end=" ", flush=True)
        r = run(inp)
        print(f"cost=${r.get('cost_usd', 0):.6f} latency={r.get('latency_s', 0)}s escalations={r.get('escalations', 0)}")
        results.append(r)
        time.sleep(0.5)  # be polite

    # Aggregate
    fit_count = sum(1 for r in results if r.get("escalations", 0) == 0 and "error" not in r)
    esc_count = sum(1 for r in results if r.get("escalations", 0) > 0)
    err_count = sum(1 for r in results if "error" in r)
    latencies = [r["latency_s"] for r in results if "latency_s" in r]
    costs = [r["cost_usd"] for r in results if "cost_usd" in r]

    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)
    print(f"Inputs tested:          {len(INPUTS)}")
    print(f"Fit (0 escalations):    {fit_count} ({100*fit_count/len(INPUTS):.1f}%)")
    print(f"Escalated:              {esc_count} ({100*esc_count/len(INPUTS):.1f}%)")
    print(f"Errored:                {err_count}")
    print(f"Median latency:         {statistics.median(latencies):.2f}s")
    print(f"Mean cost per run:      ${statistics.mean(costs):.6f}")
    print(f"Total cost (all 20):    ${sum(costs):.4f}")
    print("=" * 60)

    with open("experiment_results.json", "w") as f:
        json.dump({"inputs": INPUTS, "results": results, "summary": {
            "fit_rate": 100 * fit_count / len(INPUTS),
            "escalation_rate": 100 * esc_count / len(INPUTS),
            "median_latency_s": statistics.median(latencies),
            "mean_cost_usd": statistics.mean(costs),
            "total_cost_usd": sum(costs),
        }}, f, indent=2)
    print("\nSaved: experiment_results.json")
