#!/usr/bin/env python3
"""
Task 8: Production Monitoring Dashboard (Capstone)
Build a live Gradio dashboard to monitor vLLM inference metrics.
"""

import os
import json
import time
import html
import subprocess
import signal
from lab_paths import MARKERS_DIR

# Configure vLLM for CPU-only execution (in case server needs restart)
os.environ["VLLM_TARGET_DEVICE"] = "cpu"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.pop("VLLM_CPU_KVCACHE_SPACE", None)
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# Disable Gradio analytics to avoid CORS errors behind reverse proxy
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"


def main():
    print("=" * 65)
    print("Task 8: Production Monitoring Dashboard (Capstone)")
    print("=" * 65)

    import gradio as gr
    import requests

    server_url = "http://localhost:8000"
    model_name = "HuggingFaceTB/SmolLM-135M"

    # Verify server is running
    try:
        resp = requests.get(f"{server_url}/health")
        if resp.status_code != 200:
            raise Exception("Server not healthy")
    except Exception:
        print("\nERROR: vLLM server is not running on port 8000.")
        print("Run Task 5 first: python 5.api.server.py")
        return

    print(f"\nServer: {server_url} (running)")
    print(f"Dashboard will be available at: http://localhost:7860")
    print("-" * 65)

    # Load previous results
    hf_baseline = {}
    hf_baseline_file = MARKERS_DIR / "hf_baseline.txt"
    if hf_baseline_file.exists():
        with open(hf_baseline_file, "r") as f:
            for line in f:
                key, value = line.strip().split("=")
                hf_baseline[key] = float(value)

    vllm_baseline = {}
    vllm_baseline_file = MARKERS_DIR / "vllm_baseline.txt"
    if vllm_baseline_file.exists():
        with open(vllm_baseline_file, "r") as f:
            for line in f:
                key, value = line.strip().split("=")
                vllm_baseline[key] = float(value)

    load_test_results = []
    load_results_file = MARKERS_DIR / "load_test_results.json"
    if load_results_file.exists():
        with open(load_results_file, "r") as f:
            load_test_results = json.load(f)

    tuning_results = []
    tuning_results_file = MARKERS_DIR / "tuning_results.json"
    if tuning_results_file.exists():
        with open(tuning_results_file, "r") as f:
            tuning_results = json.load(f)

    def get_live_metrics():
        """Send a test request and return latency and token count."""
        try:
            payload = {
                "model": model_name,
                "prompt": "Hello, how are you?",
                "max_tokens": 20,
                "temperature": 0.7,
            }
            start = time.time()
            resp = requests.post(
                f"{server_url}/v1/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=120,
            )
            latency = time.time() - start
            if not resp.ok:
                return {
                    "latency": round(latency, 3),
                    "tokens": 0,
                    "tokens_per_second": 0,
                    "status": f"error: HTTP {resp.status_code}",
                }
            data = resp.json()
            tokens = data.get("usage", {}).get("completion_tokens", 0)
            tps = tokens / latency if latency > 0 else 0
            return {
                "latency": round(latency, 3),
                "tokens": tokens,
                "tokens_per_second": round(tps, 1),
                "status": "healthy",
            }
        except Exception as e:
            return {
                "latency": 0,
                "tokens": 0,
                "tokens_per_second": 0,
                "status": f"error: {str(e)}",
            }

    hf_tps = hf_baseline.get("tokens_per_second", 0)
    vllm_tps = vllm_baseline.get("tokens_per_second", 0)
    peak_load_result = max(
        load_test_results,
        key=lambda result: result["throughput"],
        default={"throughput": vllm_tps, "users": 1},
    )
    peak_load = peak_load_result["throughput"]
    peak_load_users = peak_load_result["users"]
    load_baseline = next(
        (result["throughput"] for result in load_test_results if result["users"] == 1),
        vllm_tps,
    )
    load_scale = peak_load / load_baseline if load_baseline > 0 else 0
    single_request_delta = (
        (vllm_tps / hf_tps - 1) * 100 if hf_tps > 0 else 0
    )

    # --- THEME AND CSS (following llm-settings-lab pattern) ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def make_comparison_chart():
        """Show the close single-request result and concurrency scaling separately."""
        fig, (single_ax, load_ax) = plt.subplots(
            1, 2, figsize=(10, 4), facecolor="#101722",
            gridspec_kw={"width_ratios": [1, 1.35]},
        )
        for ax in (single_ax, load_ax):
            ax.set_facecolor("#101722")
            ax.tick_params(colors="#a9b4c2", labelsize=9)
            ax.grid(axis="y", color="#263244", linewidth=0.8)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#263244")

        single_values = [hf_tps, vllm_tps]
        single_bars = single_ax.bar(
            ["HuggingFace", "vLLM"],
            single_values,
            color=["#718096", "#43b3ae"],
            width=0.52,
        )
        single_ax.set_title("ONE REQUEST · ZOOMED VIEW", loc="left",
                            color="#a9b4c2", fontsize=9, fontweight="bold", pad=12)
        single_ax.set_ylabel("Tokens / second", color="#a9b4c2", fontsize=9)
        low = min(single_values)
        high = max(single_values)
        spread = max(high - low, high * 0.04, 1)
        single_ax.set_ylim(max(0, low - spread * 1.2), high + spread * 1.5)
        single_ax.text(
            0.5, 0.94, f"{single_request_delta:+.1f}% vLLM",
            transform=single_ax.transAxes, ha="center", va="top",
            color="#43b3ae", fontsize=11, fontweight="bold",
        )
        for bar, value in zip(single_bars, single_values):
            single_ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + spread * 0.15,
                f"{value:.1f}",
                ha="center", color="#eef3f8", fontsize=10, fontweight="bold",
            )
        single_ax.text(
            0.02, 0.02, "Zoomed y-axis", transform=single_ax.transAxes,
            color="#7e8d9c", fontsize=8,
        )

        sorted_load = sorted(load_test_results, key=lambda result: result["users"])
        if sorted_load:
            users = [result["users"] for result in sorted_load]
            throughputs = [result["throughput"] for result in sorted_load]
        else:
            users, throughputs = [1], [vllm_tps]
        load_ax.plot(
            users, throughputs, color="#43b3ae", marker="o",
            linewidth=2.5, markersize=7, zorder=3,
        )
        load_ax.fill_between(users, throughputs, color="#43b3ae", alpha=0.1)
        load_ax.axhline(
            hf_tps, color="#718096", linestyle=(0, (4, 3)), linewidth=1.2,
        )
        load_ax.text(
            0.98, hf_tps, " HF · 1-request reference",
            color="#a9b4c2", fontsize=8, va="bottom", ha="right",
            transform=load_ax.get_yaxis_transform(),
        )
        load_ax.set_title("VLLM · CONCURRENT SERVING", loc="left",
                          color="#a9b4c2", fontsize=9, fontweight="bold", pad=12)
        load_ax.set_xlabel("Concurrent users", color="#a9b4c2", fontsize=9)
        load_ax.set_ylabel("Tokens / second", color="#a9b4c2", fontsize=9)
        load_ax.set_xticks(users)
        load_ax.set_ylim(0, max(max(throughputs), hf_tps) * 1.2 or 1)
        for user_count, throughput in zip(users, throughputs):
            load_ax.annotate(
                f"{throughput:.0f}",
                (user_count, throughput),
                xytext=(0, 9), textcoords="offset points",
                ha="center", color="#eef3f8", fontsize=9, fontweight="bold",
            )
        fig.tight_layout(pad=1.5)
        return fig

    def make_tuning_chart():
        """Create tuning results chart."""
        if not tuning_results:
            return None
        fig, ax = plt.subplots(figsize=(7.2, 3.6), facecolor="#101722")
        ax.set_facecolor("#101722")
        configs = [r["config"] for r in tuning_results]
        throughputs = [r["throughput"] for r in tuning_results]
        best_index = max(range(len(throughputs)), key=throughputs.__getitem__)
        colors = ["#718096"] * len(throughputs)
        colors[best_index] = "#43b3ae"
        bars = ax.bar(configs, throughputs, color=colors, width=0.56)
        ax.set_ylabel("Tokens / second", color="#a9b4c2", fontsize=9)
        ax.tick_params(colors="#a9b4c2", labelsize=8)
        ax.grid(axis="y", color="#263244", linewidth=0.8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#263244")
        label_offset = max(throughputs, default=1) * 0.035
        for bar, val in zip(bars, throughputs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + label_offset,
                f"{val:.1f}",
                ha="center",
                fontsize=9,
                color="#eef3f8",
            )
        ax.set_ylim(0, max(throughputs) * 1.22 if max(throughputs) > 0 else 10)
        fig.tight_layout(pad=1.2)
        return fig

    def live_panel(metrics):
        status = "Operational" if metrics["status"] == "healthy" else "Degraded"
        status_class = "ok" if metrics["status"] == "healthy" else "warning"
        return f"""
        <div class="metric-grid">
          <article class="metric-card">
            <div class="metric-label">Server state</div>
            <div class="metric-value status-{status_class}"><span class="status-dot"></span>{status}</div>
            <div class="metric-detail">{html.escape(metrics["status"])}</div>
          </article>
          <article class="metric-card">
            <div class="metric-label">Throughput</div>
            <div class="metric-value">{metrics["tokens_per_second"]:.1f}<span> tok/s</span></div>
            <div class="metric-detail">Live completion rate</div>
          </article>
          <article class="metric-card">
            <div class="metric-label">Latency</div>
            <div class="metric-value">{metrics["latency"]:.3f}<span> sec</span></div>
            <div class="metric-detail">20-token probe</div>
          </article>
          <article class="metric-card">
            <div class="metric-label">Output</div>
            <div class="metric-value">{metrics["tokens"]}<span> tokens</span></div>
            <div class="metric-detail">Last request</div>
          </article>
        </div>
        """

    initial_metrics = get_live_metrics()

    def make_load_results_table():
        """Render measured concurrency results with latency and success rate."""
        peak_users = peak_load_users
        rows = "".join(
            f"""
            <tr class="{'peak-row' if result['users'] == peak_users else ''}">
              <td>{int(result['users'])}</td>
              <td>{result['throughput']:.1f} <span>tok/s</span></td>
              <td>{result['avg_latency']:.2f} <span>s</span></td>
              <td>{result['success_rate']:.0f}%</td>
            </tr>
            """
            for result in sorted(load_test_results, key=lambda item: item["users"])
        )
        return f"""
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Concurrent users</th><th>Throughput</th><th>Avg latency</th><th>Success</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        """

    def make_tuning_results_table():
        """Show the exact engine settings behind each tuning measurement."""
        best_config = max(tuning_results, key=lambda result: result["throughput"])
        rows = "".join(
            f"""
            <tr class="{'peak-row' if result is best_config else ''}">
              <td>{html.escape(result['config'])}</td>
              <td>{int(result['max_model_len'])}</td>
              <td>{int(result['max_num_seqs'])}</td>
              <td>{result['throughput']:.1f} <span>tok/s</span></td>
              <td>{result['avg_latency']:.2f} <span>s</span></td>
            </tr>
            """
            for result in tuning_results
        )
        return f"""
        <div class="table-wrap">
          <table class="data-table">
            <thead><tr><th>Configuration</th><th>Context limit</th><th>Max sequences</th><th>Throughput</th><th>Avg latency</th></tr></thead>
            <tbody>{rows}</tbody>
          </table>
        </div>
        """

    custom_css = """
    :root { --ink:#edf3f7; --muted:#9aa8b6; --line:#263244; --panel:#101722; --teal:#43b3ae; }
    .gradio-container { max-width: 1180px !important; margin: 0 auto !important; padding: 28px 24px 48px !important; }
    body, .gradio-container { background: #0b1119 !important; }
    .topbar { display:flex; align-items:flex-end; justify-content:space-between; gap:24px; padding: 10px 0 22px; border-bottom:1px solid var(--line); }
    .eyebrow { color:#43b3ae; font-size:11px; line-height:1; letter-spacing:.18em; text-transform:uppercase; font-weight:800; margin-bottom:9px; }
    .topbar h1 { margin:0; color:var(--ink); font-size:34px; line-height:1.1; letter-spacing:-.035em; }
    .topbar p { margin:7px 0 0; color:var(--muted); font-size:14px; }
    .model-tag { border:1px solid var(--line); border-radius:999px; color:#bdc8d3; padding:8px 12px; font-size:12px; white-space:nowrap; }
    .metric-grid { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:18px 0 12px; }
    .metric-card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px 18px; min-height:108px; }
    .metric-label { color:var(--muted); font-size:11px; text-transform:uppercase; letter-spacing:.11em; font-weight:700; }
    .metric-value { color:var(--ink); font-size:26px; line-height:1.15; margin-top:12px; font-weight:750; letter-spacing:-.02em; }
    .metric-value span { color:#aebbc7; font-size:13px; font-weight:600; }
    .metric-detail { color:#7e8d9c; font-size:12px; margin-top:7px; }
    .status-dot { width:8px; height:8px; display:inline-block; border-radius:50%; background:#43b3ae; margin-right:8px; vertical-align:2px; box-shadow:0 0 12px #43b3ae66; }
    .status-ok { color:#79d6b1; font-size:18px; }
    .status-warning { color:#e0ad73; font-size:18px; }
    .status-warning .status-dot { background:#e0ad73; box-shadow:0 0 12px #e0ad7366; }
    .section-head { display:flex; justify-content:space-between; align-items:flex-end; margin:26px 0 10px; }
    .section-head h2 { color:var(--ink); font-size:18px; margin:0; letter-spacing:-.01em; }
    .section-head span { color:#7e8d9c; font-size:12px; }
    .panel { background:var(--panel); border:1px solid var(--line); border-radius:14px; overflow:hidden; }
    .panel-inner { padding:18px; }
    .summary-box { height:100%; display:flex; flex-direction:column; justify-content:center; background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:22px; }
    .summary-kicker { color:#43b3ae; font-size:11px; text-transform:uppercase; letter-spacing:.14em; font-weight:800; }
    .summary-value { color:var(--ink); font-size:48px; line-height:1; margin:12px 0 8px; letter-spacing:-.05em; }
    .summary-value span { color:#43b3ae; }
    .summary-copy { color:var(--muted); line-height:1.55; font-size:13px; }
    .summary-table { width:100%; margin-top:18px; border-collapse:collapse; }
    .summary-table td { padding:9px 0; border-bottom:1px solid #263244; color:#aebbc7; font-size:13px; }
    .summary-table td:last-child { text-align:right; color:var(--ink); font-weight:700; }
    .summary-table tr:last-child td { border-bottom:none; }
    .table-wrap { overflow-x:auto; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
    .data-table { width:100%; min-width:540px; border-collapse:collapse; }
    .data-table th { padding:12px 16px; text-align:left; color:#8796a5; font-size:10px; text-transform:uppercase; letter-spacing:.1em; border-bottom:1px solid var(--line); font-weight:750; }
    .data-table td { padding:13px 16px; color:#c6d0da; font-size:13px; border-bottom:1px solid #263244; white-space:nowrap; }
    .data-table th:not(:first-child), .data-table td:not(:first-child) { text-align:right; }
    .data-table td span { color:#81909f; font-size:11px; }
    .data-table tbody tr:last-child td { border-bottom:0; }
    .data-table tbody tr:hover td, .journey-table tbody tr:hover td { background:#151f2c; }
    .data-table .peak-row td { color:#8ee0c3; }
    .data-table .peak-row td:first-child { font-weight:750; }
    .result-note { color:#8796a5; font-size:12px; margin:9px 2px 0; line-height:1.5; }
    .journey-table { width:100%; border-collapse:collapse; }
    .journey-table th { color:#8796a5; font-size:10px; text-align:left; text-transform:uppercase; letter-spacing:.1em; padding:12px 16px; border-bottom:1px solid var(--line); }
    .journey-table td { padding:13px 16px; border-bottom:1px solid #263244; color:#bec9d4; font-size:13px; }
    .journey-table td:first-child { width:180px; white-space:nowrap; color:#edf3f7; font-weight:650; }
    .journey-table tr:last-child td { border-bottom:0; }
    .chart-note { color:#8796a5; font-size:12px; line-height:1.5; margin:4px 2px 0; }
    .journey-wrap { overflow-x:auto; background:var(--panel); border:1px solid var(--line); border-radius:12px; }
    button.primary { background:#43b3ae !important; color:#071116 !important; border:none !important; border-radius:8px !important; height:40px; font-weight:800 !important; }
    button.primary:hover { background:#64c7c2 !important; }
    .refresh-row { display:flex; justify-content:flex-end; margin:10px 0 0; }
    @media (max-width:760px) { .gradio-container { padding:18px 12px 36px !important; } .topbar { align-items:flex-start; } .topbar h1 { font-size:26px; } .model-tag { display:none; } .metric-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } .section-head { align-items:flex-start; flex-direction:column; gap:4px; } }
    @media (max-width:480px) { .metric-grid { grid-template-columns:1fr; } }
    """

    dashboard_theme = gr.themes.Base(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.emerald,
        neutral_hue=gr.themes.colors.slate,
    ).set(
        body_background_fill="#0b1119",
        body_background_fill_dark="#0b1119",
        background_fill_primary="#101722",
        background_fill_primary_dark="#101722",
        background_fill_secondary="#151d29",
        background_fill_secondary_dark="#151d29",
        body_text_color="#edf3f7",
        body_text_color_dark="#edf3f7",
        body_text_color_subdued="#9aa8b6",
        body_text_color_subdued_dark="#9aa8b6",
        border_color_primary="#263244",
        border_color_primary_dark="#263244",
        block_background_fill="#101722",
        block_background_fill_dark="#101722",
        block_border_color="#263244",
        block_border_color_dark="#263244",
        block_label_text_color="#aebbc7",
        block_label_text_color_dark="#aebbc7",
    )

    with gr.Blocks(
        title="vLLM Monitoring Dashboard",
    ) as dashboard:
        gr.HTML("""
        <header class="topbar">
          <div>
            <div class="eyebrow">Inference operations</div>
            <h1>Serving overview</h1>
            <p>SmolLM-135M performance and memory benchmark</p>
          </div>
          <div class="model-tag">HuggingFaceTB / SmolLM-135M</div>
        </header>
        """)

        live_metrics = gr.HTML(value=live_panel(initial_metrics))
        refresh_btn = gr.Button("Refresh live metrics", variant="primary", size="sm")
        def refresh_metrics():
            metrics = get_live_metrics()
            return live_panel(metrics)

        refresh_btn.click(fn=refresh_metrics, outputs=live_metrics)
        timer = gr.Timer(value=15)
        timer.tick(fn=refresh_metrics, outputs=live_metrics)

        gr.HTML("""
        <div class="section-head"><h2>Where vLLM gains ground</h2><span>Zoomed single-request view + full-scale concurrency</span></div>
        """)
        with gr.Row():
            with gr.Column(scale=3):
                gr.Plot(value=make_comparison_chart())
                gr.HTML("""
                <p class="chart-note">Single-request results are from one run and use a zoomed axis for readability; small differences may fall within normal run-to-run variation. Concurrent throughput is aggregate tokens per second.</p>
                """)
            with gr.Column(scale=2):
                gr.HTML(f"""
                <article class="summary-box">
                  <div class="summary-kicker">Concurrent throughput</div>
                  <div class="summary-value">{load_scale:.2f}<span>x</span></div>
                  <div class="summary-copy">At {peak_load_users} concurrent users, aggregate throughput reaches {peak_load:.1f} tok/s — versus {load_baseline:.1f} tok/s for vLLM at one user.</div>
                  <table class="summary-table">
                    <tr><td>HF · one request</td><td>{hf_tps:.1f} tok/s</td></tr>
                    <tr><td>vLLM · one request</td><td>{vllm_tps:.1f} tok/s</td></tr>
                    <tr><td>Single-request delta</td><td>{single_request_delta:+.1f}%</td></tr>
                    <tr><td>vLLM peak · {peak_load_users} users</td><td>{peak_load:.1f} tok/s</td></tr>
                  </table>
                </article>
                """)

        if load_test_results:
            gr.HTML("""
            <div class="section-head"><h2>Concurrent load results</h2><span>Throughput, latency, and request success by run</span></div>
            """)
            gr.HTML(value=make_load_results_table())
            gr.HTML("""
            <p class="result-note">Throughput is aggregate generated tokens divided by total wall time. Higher concurrency may increase throughput while also increasing per-request latency.</p>
            """)

        if tuning_results:
            gr.HTML("""
            <div class="section-head"><h2>Configuration tuning</h2><span>Measured throughput under each engine configuration</span></div>
            """)
            gr.Plot(value=make_tuning_chart())
            gr.HTML(value=make_tuning_results_table())
            gr.HTML("""
            <p class="result-note">Context limit bounds tokens per request; max sequences caps concurrent sequences. The highlighted row is the fastest result in this benchmark, not a universal best setting.</p>
            """)

        gr.HTML("""
        <div class="section-head"><h2>Lab results</h2><span>Experiment trail</span></div>
        """)
        best_tuning_result = max(
            tuning_results,
            key=lambda result: result["throughput"],
            default=None,
        )
        tuning_summary = (
            f"{html.escape(best_tuning_result['config'])} · "
            f"{best_tuning_result['throughput']:.1f} tok/s"
            if best_tuning_result
            else "No tuning results yet"
        )
        journey_rows = "".join(
            f"<tr><td>{name}</td><td>{detail}</td></tr>"
            for name, detail in [
                ("01 · Baseline", f"{hf_tps:.1f} tok/s"),
                ("02 · vLLM engine", f"{vllm_tps:.1f} tok/s · {single_request_delta:+.1f}% vs baseline"),
                ("03 · KV cache simulation", "20% utilization with contiguous allocation"),
                ("04 · Paged allocation simulation", "95% utilization in this request set"),
                ("05 · API server", "OpenAI-compatible endpoint"),
                ("06 · Concurrent load", f"{peak_load:.1f} tok/s at {peak_load_users} users"),
                ("07 · Tuning", tuning_summary),
                ("08 · Dashboard", "Live operational metrics"),
            ]
        )
        gr.HTML(f"""
        <div class="journey-wrap">
          <table class="journey-table">
            <thead><tr><th>Stage</th><th>Result</th></tr></thead>
            <tbody>{journey_rows}</tbody>
          </table>
        </div>
        """)

    # Check live metrics before launch while still allowing a dashboard
    # to be used when the serving endpoint is temporarily unavailable.
    print("\nTesting live metrics against the vLLM server...")
    metrics = get_live_metrics()
    if metrics["status"] != "healthy":
        print(f"\nWARNING: Live metrics check failed: {metrics['status']}")
        print("The dashboard will start in degraded mode and can retry live metrics.")

    # Create marker
    MARKERS_DIR.mkdir(parents=True, exist_ok=True)
    with open(MARKERS_DIR / "task8_complete.txt", "w") as f:
        f.write("TASK_8_COMPLETE\n")

    print("\nBuilding Gradio dashboard...")
    print("\nTask 8 Complete!")
    print("\nLaunching dashboard on port 7860...")
    print("Click the 'Gradio UI' button (top-right) to view the dashboard.")
    print("Press Ctrl+C to stop.\n")

    # Stop only the dashboard process previously started by this lab.
    try:
        result = subprocess.run(
            ["lsof", "-nP", "-t", "-iTCP:7860", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        for pid_text in result.stdout.splitlines():
            if not pid_text:
                continue
            pid = int(pid_text)
            if pid != os.getpid():
                os.kill(pid, signal.SIGTERM)
        time.sleep(1)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass

    dashboard.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        theme=dashboard_theme,
        css=custom_css,
    )


if __name__ == "__main__":
    main()
