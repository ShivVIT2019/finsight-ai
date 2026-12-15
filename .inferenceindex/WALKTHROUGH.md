# InferenceIndex Walkthrough

How I compiled one FinSight pipeline step as an InferenceIndex skill,
ran it against 20 varied inputs, and what I found.

## Definitions

- **InferenceIndex** — a service that watches an agent run a few times,
  learns its decision pattern, then starts answering "what tool next?"
  by itself without calling the LLM. When it's confident, it handles
  the step on a compiled path (fast, near-zero cost). When it's not,
  it escalates to the LLM.
- **FinSight** — my multi-agent app that takes a stock ticker and
  produces an investment brief. Runs on LangGraph + Nebius today,
  live on Hugging Face Spaces.
- **Compiled agent model** — the learned shortcut InferenceIndex builds
  for the common path. Replaces LLM calls on steps it has seen before.
- **Escalation** — when the compiled model isn't confident enough, it
  hands back to the LLM to make the decision. One escalation = one
  LLM call.
- **jev replay** — InferenceIndex's cache layer. When a step matches
  one it has seen, it replays the decision at effectively zero cost.
- **Skill** — a markdown file describing the steps, plus a JSON schema
  file listing the tools the skill may call.
- **Fit** — a run that finished entirely on the compiled path, with
  zero escalations. Fit rate is the single number that decides whether
  the service earns its keep on a given workload.

## Context

FinSight today calls Nebius four times per run (ticker extraction,
market data, risk, synthesis). One run costs ~$0.005 and takes ~19
seconds. The hypothesis: the top of the graph — ticker extraction
and the "should we even analyze this" check — is the same shape
every time. If InferenceIndex can learn it, I shouldn't be paying
LLM prices for decisions a compiled model can reach on its own.

## Setup

```bash
# 1. Scaffold
mkdir -p .inferenceindex/skills

# 2. Set the API key
export INFERENCEINDEX_API_KEY="<my key>"

# 3. Write the skill body (6 steps, scope rules, position-sizing)
#    → .inferenceindex/skills/produce-investment-brief.md

# 4. Write the tool schemas (4 tools, each takes ticker: string)
#    → .inferenceindex/skills/produce-investment-brief.tools.json

# 5. Upload the skill
python - <<'PY'
import json, os, requests
with open(".inferenceindex/skills/produce-investment-brief.md") as f:
    skill = f.read()
r = requests.post(
    "https://inferenceindex-skills-25534459979.us-east4.run.app/v1/skills",
    headers={"Authorization": f"Bearer {os.environ['INFERENCEINDEX_API_KEY']}"},
    json={"name": "produce-investment-brief", "skill": skill},
)
print(r.json())
PY
# → {"id": "skl_5819ac254d9e4f6e9ca2ce3a4a8ff150", "version": 1}

# 6. Save the skill id so later calls can reference it
echo '{"produce-investment-brief": {"id": "skl_5819ac254d9e4f6e9ca2ce3a4a8ff150", "version": 1}}' > .inferenceindex/skill-ids.json
```

## Smoke test — one request

```bash
python test_skill.py
```

First decision came back `calls` on `get_market_data` at confidence 0.987,
`by: "jev"`, cost $0.000064. The replay path was alive. Good signal.

## Single-ticker end-to-end

```bash
python run_skill.py
# {
#   "ticker": "AAPL",
#   "cost_usd": 0.00015958,
#   "tool_calls": 4,
#   "escalations": 0,
#   "latency_s": 3.33,
#   "steps": 4
# }
```

Full 4-tool sequence in 3.3 seconds at $0.00016, zero escalations.
At this point the loop was verified.

## The 20-input batch

```bash
python run_20_test.py
```

Twenty inputs picked to probe four behaviors:

| Category | Inputs | Testing |
|---|---|---|
| Large-cap tickers | AAPL, NVDA, MSFT, GOOGL, META, TSLA, AMZN, AMD | Happy path |
| Mid-cap / coverage | CRWD, ROKU, VSEC | Peer-set variation |
| Company names | "Apple", "Microsoft", "Tesla" | Name → ticker normalization |
| Misspelling | "Aple" | Fuzzy normalization |
| Foreign ADRs | TSM, BABA | Scope boundary |
| ETFs | SPY, QQQ | Scope rejection |
| Crypto | BTC-USD | Scope rejection |

## Results

Full breakdown in `experiment_results.json`. Headline:

| Metric | Value |
|---|---|
| Inputs run | 20 (0 errored) |
| Fit (0 escalations) | 9 / 20 (45%) |
| Escalated (≥1 escalation) | 11 / 20 (55%) |
| Median latency per run | 3.44 s |
| Mean cost per run | $0.000251 |
| Total cost (20 runs) | $0.0050 |

Against the pure-Nebius baseline FinSight uses today (~$0.005 per run,
~19s median), that is roughly **95% cheaper and 5× faster** on this
workload.

## What held up

- **Scope rejection** — SPY, QQQ, BTC-USD finished in 0.42–0.52 s at
  ~$0.000045 each, with zero tool calls. The compiled model learned
  to reject out-of-scope inputs without touching the LLM. This was
  the biggest surprise and the strongest result.
- **Name normalization** — "Apple", "Microsoft", and even the
  misspelled "Aple" ran end-to-end on the compiled path at zero
  escalations. The jev replayer handled the fuzzy case.
- **Mid-caps and ADRs** — GOOGL, META, AMD, CRWD, ROKU, TSM, BABA,
  VSEC each escalated exactly once. One LLM nudge, then the loop
  returned to the compiled path. Still ~20× cheaper than a pure-LLM
  run.

## What broke — the pathological case

Input: **"Tesla"** (the plain-English company name).

Result: 13 escalations, 10.81 s, $0.000837. Worst run by every metric.

Root cause is on my side, not InferenceIndex's: my yfinance wrapper
404s on the uppercased symbol "TESLA" instead of resolving it to
"TSLA". The compiled model, correctly, did not want to return
garbage, so it kept escalating to recover. There is no per-run
escalation cap today, so the loop ran until it happened to get a
response it could finish on.

This is a skill-authoring edge case. The fix is a deterministic
company-name → ticker map before the tool call, and a `not found`
return from the skill when the resolver fails. From InferenceIndex's
side, the cleaner failure shape would be a configurable escalation
budget per run so a stuck skill fails fast and visibly.

## Observations

1. The compiled model is at its best on the parts of the graph that
   look identical across runs — scope rejection, name normalization,
   the first tool call. That is where the cost-per-run collapses.
2. The compiled-vs-escalation split is not a model bug; it's a
   decision the skill author has to help make. The skill needs to
   return cleanly when it's out of its depth, rather than keep
   calling tools.
3. Even at 55% escalation rate, total spend across 20 runs was
   $0.005. The economics still work, because one LLM nudge per run
   is a small fraction of a full-pipeline LLM run.

## Open questions

1. Is there a recommended way to bound escalations per run, or is
   that left to the skill author?
2. What is the right pattern for "I don't know" in the skill body?
3. How does the jev cache behave on repeat inputs over days or
   weeks — does fit rate climb?

Answered over email: no per-run cap today; built-in budget is 40
calls per run (25 compiled + 15 LLM after handoff); for the Tesla
case, have the skill return "not found" on resolver failure.
