"""
FinSight AI — Gradio UI
Thin frontend over graph.pipeline.run_analysis (inline mode).
Deploys to Hugging Face Spaces (Gradio SDK, free CPU/ZeroGPU tier).
"""
import os
import gradio as gr

try:
    import spaces  # HF ZeroGPU runtime
    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False
from graph.pipeline import run_analysis


def _fmt(v, kind="num"):
    if v is None:
        return "—"
    try:
        if kind == "price":
            return f"${float(v):.2f}"
        if kind == "pct":
            return f"{float(v) * 100:.2f}%"
        if kind == "num":
            return f"{float(v):.2f}"
        if kind == "int":
            return f"{int(v):,}"
    except (TypeError, ValueError):
        return str(v)
    return str(v)


@(spaces.GPU(duration=60) if _HAS_SPACES else lambda f: f)
def analyze(symbol: str, question: str):
    if not symbol or not symbol.strip():
        return "⚠️ Enter a ticker symbol.", "", "", "", "", ""

    symbol = symbol.strip().upper()
    question = (question or "").strip() or f"Should I invest in {symbol} right now?"

    try:
        result = run_analysis(question, symbol)
    except Exception as e:
        return f"❌ Pipeline error: `{type(e).__name__}: {e}`", "", "", "", "", ""

    md = result.get("market_data") or {}
    rm = result.get("risk_metrics") or {}

    header = (
        f"### {symbol} — {md.get('sector', '—')} · {md.get('industry', '—')}\n"
        f"**Confidence:** {result.get('confidence', '—')} · "
        f"**Processed in:** {result.get('processing_time_seconds', 0):.2f}s · "
        f"**Model:** `{result.get('model_used', '—')}`"
    )

    metrics = (
        "| Price | P/E | Fwd P/E | Beta | 52w High | 52w Low | Volatility | Sharpe | Max DD | Risk Score | Risk Tier |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|\n"
        f"| {_fmt(md.get('current_price'), 'price')} "
        f"| {_fmt(md.get('pe_ratio'))} "
        f"| {_fmt(md.get('forward_pe'))} "
        f"| {_fmt(md.get('beta'))} "
        f"| {_fmt(md.get('fifty_two_week_high'), 'price')} "
        f"| {_fmt(md.get('fifty_two_week_low'), 'price')} "
        f"| {_fmt(rm.get('volatility'), 'pct')} "
        f"| {_fmt(rm.get('sharpe_ratio'))} "
        f"| {_fmt(rm.get('max_drawdown'), 'pct')} "
        f"| {_fmt(rm.get('risk_score'))} "
        f"| {rm.get('risk_tier', '—')} |"
    )

    brief = result.get("final_answer") or "_No investment brief generated._"
    research = result.get("research_summary") or "_No research summary._"
    risk_narr = result.get("risk_assessment") or "_No risk assessment._"
    tools = result.get("tools_called") or []
    tools_md = (
        "\n".join(f"- `{t.get('tool', '?')}`" for t in tools)
        if tools
        else "_No tools were called._"
    )

    return header, metrics, brief, research, risk_narr, tools_md


EXAMPLES = [
    ["AAPL", "Should I invest in this stock right now?"],
    ["NVDA", "How risky is this stock given recent AI hype?"],
    ["TSLA", "Is this a good long-term hold?"],
    ["MSFT", "Compare this to its peers."],
]

with gr.Blocks(title="FinSight AI") as demo:
    gr.Markdown(
        """
# 📈 FinSight AI — Multi-Agent Financial Intelligence

A **LangGraph** pipeline where a **Research Agent** and a **Risk Agent** collaborate
through typed shared state, calling real financial tools (yfinance) via a
**Nebius / `openai/gpt-oss-120b`** function-calling loop, then synthesizing an
auditable investment brief.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            symbol_in = gr.Textbox(
                label="Ticker symbol",
                placeholder="e.g. AAPL, NVDA, TSLA",
                value="AAPL",
                max_lines=1,
            )
            question_in = gr.Textbox(
                label="Your question",
                placeholder="Should I invest in this stock right now?",
                value="Should I invest in this stock right now?",
                lines=3,
            )
            analyze_btn = gr.Button("🔍 Analyze", variant="primary", size="lg")
            gr.Examples(
                examples=EXAMPLES,
                inputs=[symbol_in, question_in],
                label="Try an example",
            )
            gr.Markdown(
                "> First request may take **15–25s** "
                "(two agent loops + yfinance fetches + synthesis)."
            )

        with gr.Column(scale=2):
            header_out = gr.Markdown()
            metrics_out = gr.Markdown()

    with gr.Tabs():
        with gr.Tab("📝 Investment Brief"):
            brief_out = gr.Markdown()
        with gr.Tab("🔬 Research Summary"):
            research_out = gr.Markdown()
        with gr.Tab("⚠️ Risk Assessment"):
            risk_out = gr.Markdown()
        with gr.Tab("🛠️ Tools Called"):
            tools_out = gr.Markdown()

    analyze_btn.click(
        fn=analyze,
        inputs=[symbol_in, question_in],
        outputs=[header_out, metrics_out, brief_out, research_out, risk_out, tools_out],
    )

    gr.Markdown(
        "---\n"
        "Built by **Sivasai Atchyut Akella** · "
        "[GitHub](https://github.com/ShivVIT2019/finsight-ai) · "
        "[LinkedIn](https://linkedin.com/in/atchyut)"
    )


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="purple"))
