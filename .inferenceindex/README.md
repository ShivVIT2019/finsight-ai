# InferenceIndex experiment

Compiling one FinSight pipeline step (the full "analyze a stock" flow)
as an InferenceIndex skill, then running it across 20 varied inputs
to measure fit rate, escalation rate, latency and cost against the
pure-Nebius baseline FinSight uses today.

## Skill

- `skills/produce-investment-brief.md` — the skill body (6 steps,
  returns a structured investment brief with a position-sizing rule).
- `skills/produce-investment-brief.tools.json` — the 4 tool schemas
  the skill may call, lifted from `agents/mcp_tools.py`.
- `skill-ids.json` — the uploaded skill's id + version (pointer, not
  the skill itself).

## How to reproduce

```bash
# 1. Install
pip install openai requests yfinance

# 2. Set the API key
export INFERENCEINDEX_API_KEY="<your key>"

# 3. Upload the skill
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

# 4. Smoke test — one request
python ../test_skill.py

# 5. Full loop — single ticker
python ../run_skill.py

# 6. Batch — 20 varied inputs, writes experiment_results.json
python ../run_20_test.py
```

## Results (latest run)

20 of 20 inputs completed with 0 errors.

| Metric | Value |
| --- | --- |
| Fit (0 escalations) | 9 / 20 (45%) |
| Escalated (≥1 escalation) | 11 / 20 (55%) |
| Median latency per run | 3.44 s |
| Mean cost per run | $0.000251 |
| Total cost (20 runs) | $0.0050 |

Full per-input breakdown in `../experiment_results.json`.

### Highlights

- **Scope rejection** (SPY, QQQ, BTC-USD) finished in 0.42–0.52 s at
  ~$0.000045 each with zero tool calls. The compiled model learned to
  reject out-of-scope inputs without touching the LLM.
- **Name normalization** worked for "Apple", "Microsoft", and even the
  misspelled "Aple" — all ran end-to-end on the compiled path.
- **Mid-caps and foreign ADRs** (GOOGL, META, AMD, CRWD, ROKU, TSM,
  BABA, VSEC) escalated exactly once each — still ~20× cheaper than a
  pure-LLM run.
- **One pathological case**: `Tesla` (the plain-English company name)
  hit 13 escalations and cost $0.000837 because the yfinance wrapper
  404'd on the uppercased "TESLA" symbol. Skill-authoring edge case,
  fixed by adding a deterministic company-name → ticker map before the
  tool call.

## Baseline comparison

| Metric | Pure Nebius (est.) | InferenceIndex | Delta |
| --- | --- | --- | --- |
| Mean cost per run | ~$0.005 | $0.000251 | −95% |
| Median latency | ~18.7 s | 3.44 s | −82% |
| Scope-rejection latency | ~18 s | 0.45 s | 40× faster |
| Fit rate (no LLM) | 0% | 45% | — |
