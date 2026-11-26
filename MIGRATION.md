# FinSight AI — Migration Journal (Gemini/Cloud Run → Nebius/HF Spaces)

**TL;DR:** FinSight started on **Google Gemini + Cloud Run**. The Cloud Run demo
eventually died (500s) and the Gemini free tier was tight. In **Nov 2026** I
migrated the LLM layer to **Nebius Token Factory** (`openai/gpt-oss-120b`,
OpenAI-compatible API) and redeployed the UI as a **Gradio app on Hugging Face
Spaces**. Nothing in the agent graph or tool layer changed — only the LLM client
and the deployment target.

**Live demo:** https://huggingface.co/spaces/sivasaiatchyut/finsight-ai
**Code:** https://github.com/ShivVIT2019/finsight-ai

---

## Past: how FinSight was built (Sept–Oct 2026)

### v1 — Gemini 2.5 Flash on AI Studio + Cloud Run (Sept 2026)
- Research Agent and Risk Agent each drove a **Gemini function-calling loop**
  using `google-genai`, calling real `yfinance` tools via a shared
  `FINANCIAL_TOOLS` schema in `agents/mcp_tools.py`.
- Orchestration in `graph/pipeline.py` (LangGraph `StateGraph`:
  `extract_symbol → research → risk → synthesize → END`).
- Backend `api/main.py` (FastAPI, single `POST /analyze` endpoint).
- Frontend `dashboard/app.py` (Streamlit, talked to FastAPI over HTTP).
- Deployed to **Google Cloud Run** (Dockerfile build, 300s timeout,
  2GB / 2 vCPU). `GEMINI_API_KEY` mounted at runtime via Secret Manager.

### v2 — Vertex AI service-account auth (Oct 2026)
- Hit the **20 requests/day free-tier cap** on AI Studio right after sharing
  the demo link to interviewers.
- Migrated auth from AI Studio API key to **Vertex AI** with Application
  Default Credentials (ADC) via a service account. No more Secret Manager
  mount, no more rate limit, same model.

### End of v2 — the dead-demo state (Nov 2026)
- Cloud Run service started returning **500s** on every request. Cold-start
  behavior had always been slow; past some retention window it stopped coming
  back at all. The URL was still on my resume and portfolio.
- Separately: Gemini billing had become non-trivial as I tested, and HF Spaces
  looked like the sustainable free home.

---

## Present: what FinSight is now (Nov 2026)

### v3 — Nebius Token Factory + HF Spaces Gradio
- **LLM client:** `openai` Python SDK (`1.107.1`) pointed at Nebius Token
  Factory's OpenAI-compatible endpoint. Model: `openai/gpt-oss-120b`.
- **Tool schema conversion:** `FINANCIAL_TOOLS` in `agents/mcp_tools.py` still
  uses the Claude-style `input_schema` shape (unchanged). Both agents now
  convert that at runtime to the OpenAI tool shape via a local
  `_to_openai_tools()` helper.
- **Message loop:** Switched from Gemini's `Part.from_function_response`
  pattern to OpenAI-style `tool_calls` with `role: "tool"` replies.
- **Backend:** FastAPI is still there for local Mode B, but on HF Spaces the
  Gradio `app.py` calls `graph.pipeline.run_analysis()` inline — single
  container, no HTTP hop.
- **UI:** `app.py` (Gradio Blocks) at the repo root. The old
  `dashboard/app.py` (Streamlit) still works locally for Mode B.
- **Deploy:** HF Spaces (Gradio SDK, ZeroGPU free tier). `NEBIUS_API_KEY`
  held as a Space secret.

The graph, the typed state (`FinState`), the four tools
(`get_market_data`, `calculate_risk_metrics`, `compare_peers`,
`get_financial_summary`), and the risk math are all **unchanged**. Only the
LLM layer and the frontend host moved.

---

## The migration in commands (reproducible recipe)

> Assumes macOS + Homebrew + `python3.11` installed + a GitHub repo already
> cloned at `~/Downloads/Main Projects/finsight-ai`.

### 1. Get a Nebius Token Factory API key
Create one at https://studio.nebius.com/, copy it, and verify it with a
cheap `curl`:
```bash
export NEBIUS_API_KEY="v1.…"
curl -s https://api.studio.nebius.com/v1/chat/completions \
  -H "Authorization: Bearer $NEBIUS_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"openai/gpt-oss-120b","messages":[{"role":"user","content":"Say OK"}]}' \
  | head
```

### 2. Rebuild the venv on Python 3.11 (NOT 3.14)
```bash
cd ~/Downloads/"Main Projects"/finsight-ai
rm -rf venv
/opt/homebrew/bin/python3.11 -m venv venv
source venv/bin/activate
python --version   # should say 3.11.x
pip install -q --upgrade pip
pip install -q openai==1.107.1 langgraph yfinance pandas numpy pydantic python-dotenv
```

### 3. Port the two agents + pipeline to Nebius
Replace all three files (`agents/research_agent.py`, `agents/risk_agent.py`,
`graph/pipeline.py`) with their OpenAI-SDK equivalents. Key swaps:

- `from openai import OpenAI` instead of `from google import genai`
- `client = OpenAI(api_key=os.environ["NEBIUS_API_KEY"], base_url="https://api.studio.nebius.com/v1")`
- `client.chat.completions.create(model=MODEL, messages=..., tools=_OPENAI_TOOLS, tool_choice="auto")`
- Message loop uses `msg.tool_calls` and `{"role": "tool", "tool_call_id": ..., "content": ...}`
- Add `_to_openai_tools()` to wrap each `FINANCIAL_TOOLS` entry as
  `{"type": "function", "function": {"name": ..., "description": ..., "parameters": schema}}`

Verify each one in isolation:
```bash
python3 -c "from agents.research_agent import research_agent_run; \
  import json; print(json.dumps(research_agent_run('AAPL'), indent=2)[:400])"
python3 -c "from agents.risk_agent import risk_agent_run; \
  import json; print(json.dumps(risk_agent_run('AAPL'), indent=2)[:400])"
python3 -c "from graph.pipeline import run_analysis; \
  print(run_analysis('AAPL check', 'AAPL')['confidence'])"
```

### 4. Write a Gradio `app.py` at the repo root
Inline call to `run_analysis`, with `@spaces.GPU` decorator (ZeroGPU runtime
requires at least one GPU-decorated function even if the function never
touches a GPU):
```python
import gradio as gr
try:
    import spaces
    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False
from graph.pipeline import run_analysis

@(spaces.GPU(duration=60) if _HAS_SPACES else lambda f: f)
def analyze(symbol, question):
    return run_analysis(question or f"Analyze {symbol}", symbol.upper())
```

### 5. HF Spaces README frontmatter
```yaml
---
title: FinSight AI
emoji: 📈
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: mit
---
```

### 6. Create the Space + add the secret
- UI: https://huggingface.co/new-space → **Gradio** SDK + **Blank** template
  + **ZeroGPU** hardware (free) + Public.
- Settings → Variables and secrets → add `NEBIUS_API_KEY`.

### 7. Add HF as a git remote and push
```bash
git remote add hf https://huggingface.co/spaces/sivasaiatchyut/finsight-ai
git push hf main --force   # overwrites the auto-generated starter README
```
When prompted for a password, paste an **HF access token with write scope**
(create one at https://huggingface.co/settings/tokens).

### 8. Watch the Space build
Go to the Space URL. Expect **3–7 min** on first build (installing deps
from scratch). Statuses: `Building` → `Running` (success) or
`Runtime error` (click **Logs**).

---

## Mistakes & lessons (honest list)

Things that went wrong, and what fixed each one. Worth reading before
redoing this.

### 1. Leaked API key in an uncommitted diff
A broken earlier attempt had literally hard-coded the Gemini API key into
`api_key=os.environ.get("AQ.Ab8RN6L8...")`. The env-var name was the key
itself.
**Fix:** rotated the Gemini key at AI Studio, then
`git stash push -m "broken-leaked-key-attempt" --include-untracked`.
**Lesson:** always rotate first, then stash. Never push even locally until
`git diff` and `git status` show nothing surprising.

### 2. Homebrew `python3` was 3.14 (bleeding edge) and broke pip
`python3 -m venv venv` created a 3.14 venv where `pip install` crashed with
an `AssertionError` deep in the wheel resolver.
**Fix:** explicitly use `/opt/homebrew/bin/python3.11 -m venv venv`.
**Lesson:** pin the Python minor version when creating the venv. Never
trust whatever `python3` resolves to.

### 3. venv that looked activated but pointed at the wrong binaries
`(venv)` showed in the prompt, but `which python3` resolved to Homebrew
and `which pip` resolved to `~/Library/Python/3.9/bin/pip`. `openai` was
installed in the Library path, invisible to the Homebrew Python actually
running.
**Fix:** `rm -rf venv && python3.11 -m venv venv && source venv/bin/activate`
and always run via `python3 -m streamlit run …` (not bare `streamlit`),
so `python3` is the venv's.
**Lesson:** after activating a venv, verify with
`which python3 && which pip && python3 -c "import sys; print(sys.prefix)"`.

### 4. Paste-truncated heredocs left the shell stuck
`cat > file.py << 'PYEOF'` with multi-KB content sometimes truncated mid-paste
and left zsh waiting for `PYEOF` that never came.
**Fix:** switch to Python bootstrap scripts — write the real file from a
small `cat > /tmp/write_x.py << PYEOF` whose body is just `open("...", "w").write("""...""")`.
**Lesson:** for any file bigger than ~40 lines, don't paste directly into
the shell; write it via a short script.

### 5. Nebius "model_not_found" on first Llama call
`meta-llama/Meta-Llama-3.1-70B-Instruct` is not what Nebius actually serves.
**Fix:** hit the models endpoint and pick a real one:
```bash
curl -s https://api.studio.nebius.com/v1/models \
  -H "Authorization: Bearer $NEBIUS_API_KEY" | jq '.data[].id'
```
Picked `openai/gpt-oss-120b` for function-calling reliability.
**Lesson:** list models on any new provider before hard-coding one.

### 6. ZeroGPU only works with Gradio SDK
First HF Space was created as Streamlit (via README frontmatter). HF
rejected it: *"ZeroGPU is only available on Gradio SDK."*
**Fix:** either (a) switch to Gradio, or (b) pay PRO for CPU basic on
Streamlit. Chose (a) — rewrote the dashboard as Gradio.
**Lesson:** on free HF tier right now, **Gradio is the default path**.
Streamlit is PRO-only unless you host the compute yourself.

### 7. Static Spaces can't hold secrets
Tried the workaround of creating a Static Space (free, no PRO) and relying
on the README frontmatter to flip it to Streamlit on push. Settings tab
said: *"Secrets are not available for static Spaces."*
**Fix:** delete, switch to Gradio SDK.
**Lesson:** Static Spaces are **HTML-only on a CDN** — no Python runtime,
no secrets. Not a workaround for a Python app.

### 8. Gradio Space refused to start: "No `@spaces.GPU` function detected"
ZeroGPU runtime scans the app for a `@spaces.GPU`-decorated function at
startup. Our pipeline uses no GPU (Nebius handles all inference), so there
was nothing to decorate.
**Fix:** import `spaces` and decorate `analyze` with
`@spaces.GPU(duration=60)`. The decorator is effectively a no-op for us,
but it satisfies the startup check. Wrap the import in `try/except` so the
app still runs locally.
**Lesson:** ZeroGPU is less "free CPU/GPU on demand" and more "Gradio
app that *must* own a GPU function." Design around it.

### 9. Cosmetic Gradio 6.0 breaking change
`theme=` parameter was moved from `gr.Blocks()` to `demo.launch()`. Old
call pattern emits a `UserWarning` but still works.
**Fix:** move `theme=` to `launch()`.
**Lesson:** Gradio 6 has a few API-surface moves worth skimming the
changelog for before upgrading.

---

## Timeline summary

| When | What |
|---|---|
| Sept 2026 | v1 — Gemini + Cloud Run live |
| Oct 2026 | v2 — Vertex ADC auth |
| Nov 2026 | Cloud Run demo dies (500s on every request) |
| Nov 25 (Wed) | Migration started: Nebius API key, rebuilt venv, ported both agents + pipeline, Streamlit dashboard verified end-to-end locally |
| Nov 26 (Thu) | Rewrote dashboard as Gradio; HF Space deployed and live |

---

## Credits

Thanks to the Nebius team for the $25 Token Factory credits that made
this migration free to experiment with, and to Hugging Face for the free
Gradio Spaces tier that hosts the demo today.
