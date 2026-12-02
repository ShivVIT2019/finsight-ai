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


# FinSight AI — Multi-Agent Financial Intelligence

> 🟢 **Live demo:** [huggingface.co/spaces/sivasaiatchyut/finsight-ai](https://huggingface.co/spaces/sivasaiatchyut/finsight-ai)

A **LangGraph-powered multi-agent system** where specialized AI agents collaborate to deliver real-time financial analysis. Two agents — a Research Agent and a Risk Agent — share state, invoke real financial tools through a function-calling loop, and produce auditable investment briefs through an orchestrated pipeline.

Built as a portfolio project demonstrating **agentic AI architecture, tool-use orchestration via the Model Context Protocol (MCP), and production ML system design** for financial applications.

---

## Architecture
```mermaid
flowchart TD
 Q["User Query<br/>(natural language)"] --> O["LangGraph Orchestrator<br/>(State Machine + Routing)"]
 O --> R["Research Agent<br/>market data, financials, peers"]
 O --> K["Risk Agent<br/>risk metrics, scorer"]
 R -->|"Nebius function-calling loop<br/>openai/gpt-oss-120b"| T1[(Shared yfinance tool impls)]
 K -->|"Nebius function-calling loop"| T2[(Shared yfinance tool impls)]
 T1 --> S[["Typed Shared State<br/>FinState"]]
 T2 --> S
 S --> SY["Synthesis Node<br/>(final LLM pass)"]
 SY --> OUT["Investment Brief"]
 T1 -.->|"same schemas re-exposed"| MCP["FastMCP Server<br/>for external MCP clients"]
```

- **LLM Backbone**: Nebius Token Factory (OpenAI-compatible) running `openai/gpt-oss-120b`.
- **Agents**: Each agent drives its own function-calling loop against real `yfinance` tools; the agent loop is visible and structured tool outputs are captured into typed state.
- **Typed State Schema**: `TypedDict` with explicit fields makes state flow visible in code review.

---


---

## Tools layer

Both agents use the same four tool functions, which hit Yahoo Finance through `yfinance`:

| Tool | What it returns |
|---|---|
| `get_market_data(ticker)` | Current price, volume, day high/low, 52-week range |
| `get_financial_summary(ticker)` | Revenue, net income, P/E, market cap, EPS |
| `peer_compare(ticker)` | Peer tickers in the same sector + their key metrics |
| `calculate_risk_metrics(ticker)` | Beta, volatility, Sharpe ratio, drawdown |

These same four functions are also re-exposed as an **MCP server** via FastMCP, so external clients can call them too.
```
      +-----------------------------------------+
      |           THE 4 TOOLS                   |
      |  (plain Python functions, yfinance)     |
      +--------------------+--------------------+
                           |
             +-------------+-------------+
             |                           |
             v                           v
     +---------------+           +----------------+
     |  WAY 1:       |           |  WAY 2:        |
     |  Called       |           |  Wrapped by    |
     |  DIRECTLY by  |           |  FastMCP       |
     |  Research +   |           |  server        |
     |  Risk Agents  |           |                |
     |  inside the   |           |  Exposed over  |
     |  LangGraph    |           |  MCP protocol  |
     |  pipeline     |           |  to external   |
     |               |           |  clients       |
     +---------------+           +----------------+
```

**Key point:** the agents in the LangGraph pipeline never go through FastMCP. They call the Python functions directly. FastMCP is a **side door** that lets *outside* MCP clients use the same tools.

---

## Using FinSight Tools from Your Own MCP Client

### What is MCP / FastMCP?

- **MCP (Model Context Protocol)** is an open standard from Anthropic for letting LLM clients discover and call tools exposed by a server. Think of it as "an API designed for LLMs instead of humans."
- **FastMCP** is a Python library that makes it trivial to build an MCP server. You decorate your Python functions and they become callable over MCP.

FinSight's `mcp_server/server.py` uses FastMCP to expose the 4 tools above.

### How outsiders actually use it
```
OUTSIDER WORLD FINSIGHT WORLD

+-----------------+ +---------------------+
| Claude Desktop | | FastMCP server |
| (or Cursor, or | --- MCP ---> | (localhost or |
| another MCP | protocol | hosted URL) |
| client) | | |
| | <- results - | Exposes: |
+-----------------+ | * get_market_data |
| * get_financial_.. |
| * peer_compare |
| * calculate_risk.. |
+----------+----------+
|
v
yfinance ->
Yahoo Finance
```

The outside client **never touches** the LangGraph pipeline, the Research Agent, the Risk Agent, the Nebius LLM, or the Gradio UI. It only uses the 4 tools as building blocks for its own purpose.

Example: a Claude Desktop user could ask *"Give me price, P/E, and a risk flag for NVDA, TSLA, AAPL, MSFT, AMZN as a table"* — Claude's own LLM plans the calls, hits the 4 tools via MCP, and assembles the table. Completely different output format from a FinSight brief, same tools underneath.

### Two ways to connect

**Way 1 - Run the MCP server locally (works today)**

```bash
git clone https://github.com/ShivVIT2019/finsight-ai
cd finsight-ai
pip install -r requirements.txt
python mcp_server/server.py
```

The server starts on `http://localhost:8000`. Then add to your Claude Desktop config:

```json
{
  "mcpServers": {
    "finsight": {
      "url": "http://localhost:8000"
    }
  }
}
```

Restart Claude Desktop. The 4 tools appear automatically.

**Way 2 - Connect to a hosted MCP server (future)**

If the FastMCP server is deployed publicly (e.g., on a VPS, Railway, Render, or Hugging Face Spaces), outsiders skip the clone step entirely and just point their client at the public URL:

```json
{
  "mcpServers": {
    "finsight": {
      "url": "https://<hosted-url>"
    }
  }
}
```

Currently only Way 1 is live.

---

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Agent Orchestration | **LangGraph** | Multi-agent state machine |
| LLM Backbone | **Nebius Token Factory** (`openai/gpt-oss-120b`) | Research, risk narratives, synthesis |
| Tool Protocol | **MCP (FastMCP)** | Financial tools exposed over Model Context Protocol |
| Market Data | **yfinance** | Real-time prices, fundamentals, financials |
| UI (deployed) | **Gradio** (`app.py`) | HF Spaces one-container frontend |
| UI (local alt) | **Streamlit** (`dashboard/app.py`) | Local dashboard, optional FastAPI backend |
| Risk Analytics | **NumPy / Pandas** | Volatility, Sharpe ratio, drawdown, beta |
| Deployment | **Hugging Face Spaces** (Gradio SDK, ZeroGPU free tier) | Live demo |

---

## Getting Started

### Prerequisites

- Python 3.11
- Nebius Token Factory API key ([get one here](https://studio.nebius.com/))

### Installation

```bash
git clone https://github.com/ShivVIT2019/finsight-ai.git
cd finsight-ai

python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

export NEBIUS_API_KEY="your-key-here"   # never commit this
```

### Run Locally

**Primary — Gradio (matches HF Spaces deployment):**

```bash
python app.py
# opens at http://127.0.0.1:7860
```

**Alternative — Streamlit dashboard (inline mode):**

```bash
FINSIGHT_INLINE=1 streamlit run dashboard/app.py
# opens at http://localhost:8501
```

**Alternative — Streamlit + FastAPI backend (two terminals):**

```bash
# terminal 1
uvicorn api.main:app --reload --port 8000

# terminal 2
FINSIGHT_API_URL=http://localhost:8000 streamlit run dashboard/app.py
```

### API Endpoints (FastAPI mode only)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/analyze` | Run full multi-agent analysis |
| `GET` | `/healthz` | Health check |

### Example Request

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"query": "Should I invest in NVIDIA right now?", "symbol": "NVDA"}'
```

---

## Project Structure

```
finsight-ai/
+-- app.py                 # Gradio UI (HF Spaces entry point)
+-- agents/
|   +-- research_agent.py  # Nebius function-calling loop: market data, financials, peers
|   +-- risk_agent.py      # Nebius function-calling loop: risk metrics + assessment
|   +-- mcp_tools.py       # Tool schemas + real yfinance implementations (shared)
+-- graph/
|   +-- state.py           # Typed shared state schema (FinState) with reducer
|   +-- pipeline.py        # LangGraph definition + orchestration + synthesis
+-- mcp_server/
|   +-- server.py          # FastMCP server exposing the financial tools over MCP
+-- api/
|   +-- main.py            # FastAPI endpoints (optional local backend)
+-- dashboard/
|   +-- app.py             # Streamlit UI (local alternative)
+-- requirements.txt
+-- MIGRATION.md           # Honest journal of the Gemini -> Nebius / HF migration
+-- README.md
```

## Risk Metrics Explained

| Metric | What It Measures | How It's Calculated |
|--------|-----------------|-------------------|
| **Volatility** | Price unpredictability | Annualized std dev of daily returns |
| **Sharpe Ratio** | Risk-adjusted return | (Return − Risk-free rate) / Volatility |
| **Max Drawdown** | Worst peak-to-trough decline | Max(peak − trough) / peak |
| **Beta** | Market sensitivity | Covariance with SPY / SPY variance |
| **Risk Score** | Composite risk (0–100) | Weighted combination of the above |

---

## Deployment History

- **v1 (Sept 2026)**: Multi-agent LangGraph pipeline with Research + Risk agents on Gemini 2.5 Flash; FastAPI backend + Streamlit dashboard deployed to Google Cloud Run.
- **v2 (Oct 2026)**: Migrated Gemini auth from AI Studio API key to Vertex AI service-account (ADC) to remove the free-tier 20-requests/day cap.
- **v3 (Nov 2026)**: Full migration from Gemini/Vertex to **Nebius Token Factory** (OpenAI-compatible, `openai/gpt-oss-120b`). Dashboard rewritten as a **Gradio app** and redeployed to **Hugging Face Spaces** (Gradio SDK, ZeroGPU free tier) replacing the Cloud Run demo. Pipeline, agents and tools unchanged; only the LLM client, UI framework and deployment host swapped.

---

## Migration Journal

For the full story of how FinSight moved from Gemini/Cloud Run to Nebius/HF Spaces — commands, mistakes, and lessons — see [`MIGRATION.md`](MIGRATION.md).

---

## Author

**Sivasai Atchyut Akella**
MS Computer Science (AI), Binghamton University

- Portfolio: [portfolio-nine-rho-36.vercel.app](https://portfolio-nine-rho-36.vercel.app)
- GitHub: [github.com/ShivVIT2019](https://github.com/ShivVIT2019)
- LinkedIn: [linkedin.com/in/atchyut](https://linkedin.com/in/atchyut)

---

## License

MIT
