"""Generate SVG comparison charts in img/ from benchmarks/latency_report.json."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = PROJECT_ROOT / "benchmarks" / "latency_report.json"
DEFAULT_IMG_DIR = PROJECT_ROOT / "img"

# Palette matching GLaDOS title.svg + GitHub dark card surface (readable in light & dark themes)
BG_CARD = "#0D1117"
BG_PANEL = "#161B22"
BORDER = "#30363D"
GRID = "#21262D"
TEXT_MAIN = "#F0F6FC"
TEXT_MUTED = "#8B949E"
ACCENT_ORANGE = "#F58A16"
ACCENT_GOLD = "#FDBE12"
ACCENT_CYAN = "#38BDF8"
ACCENT_GREEN = "#34D399"
ACCENT_SLATE = "#64748B"
ACCENT_RED = "#F87171"
PORTAL_BLUE = "#00A8FF"
PORTAL_BLUE_GLOW = "#38BDF8"
PORTAL_ORANGE = "#FF7B00"
FONT = "ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(title)}">',
        f'  <rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="14" fill="{BG_CARD}" stroke="{BORDER}" stroke-width="1.5" />',
    ]


def _text(
    x: float,
    y: float,
    label: str,
    size: int = 12,
    color: str = TEXT_MAIN,
    anchor: str = "start",
    weight: str = "normal",
) -> str:
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(label)}</text>'
    )


def generate_eager_vs_compiled_svg(report: dict[str, Any], out_path: Path) -> None:
    runs = {r["mode"]: r for r in report["engine_runs"]}
    eager = runs["eager"]
    comp = runs["compiled"]
    parity = report.get("engine_parity", {})
    hw = report["hardware"]["device_name"]
    n_req = report["workload"]["total_requests"]

    w, h = 920, 410
    lines = _svg_header(w, h, "GLaDOS In-Process Engine: Eager vs Compiled CUDA Graphs")
    lines.append(_text(28, 36, "GLaDOS Engine (Batch=1 & Batch=32): Eager vs. Compiled CUDA Graphs", 17, TEXT_MAIN, "start", "700"))
    lines.append(_text(28, 56, f"{hw} · {n_req} curated prompts · 3 heads (Security + 5D Routing + PII NER) · Source: benchmarks/latency_report.json", 11.5, TEXT_MUTED))

    # Left panel: p50 / p95 / p99 grouped vertical bars
    lines.append(f'  <rect x="24" y="74" width="470" height="316" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(42, 98, "Single-Prompt Latency Quantiles (ms, lower is better)", 13, TEXT_MAIN, "start", "600"))

    # Legend on its own row below panel title to prevent text overlap
    lines.append(f'  <rect x="42" y="110" width="10" height="10" rx="2" fill="{ACCENT_SLATE}" />')
    lines.append(_text(57, 119, "Eager", 11, TEXT_MUTED))
    lines.append(f'  <rect x="110" y="110" width="10" height="10" rx="2" fill="{ACCENT_ORANGE}" />')
    lines.append(_text(125, 119, "Compiled (CUDA Graphs)", 11, TEXT_MAIN))

    chart_x, chart_y, chart_w, chart_h = 72, 138, 396, 206
    max_y = 75.0
    for tick in (0, 15, 30, 45, 60, 75):
        ty = chart_y + chart_h - (tick / max_y) * chart_h
        lines.append(f'  <line x1="{chart_x}" y1="{ty:.1f}" x2="{chart_x + chart_w}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(_text(chart_x - 8, ty + 4, f"{tick}", 10.5, TEXT_MUTED, "end"))

    # 10 ms SLA threshold line
    sla_y = chart_y + chart_h - (10.0 / max_y) * chart_h
    lines.append(f'  <line x1="{chart_x}" y1="{sla_y:.1f}" x2="{chart_x + chart_w}" y2="{sla_y:.1f}" stroke="{ACCENT_GREEN}" stroke-width="1.5" stroke-dasharray="5 4" />')
    lines.append(_text(chart_x + chart_w - 2, sla_y - 5, "10 ms Target SLA", 10, ACCENT_GREEN, "end", "600"))

    metrics = [
        ("p50", eager["latency_wall_ms"]["p50_ms"], comp["latency_wall_ms"]["p50_ms"]),
        ("p95", eager["latency_wall_ms"]["p95_ms"], comp["latency_wall_ms"]["p95_ms"]),
        ("p99", eager["latency_wall_ms"]["p99_ms"], comp["latency_wall_ms"]["p99_ms"]),
    ]
    group_w = chart_w / len(metrics)
    bar_w = 38
    for idx, (lbl, ev, cv) in enumerate(metrics):
        cx = chart_x + group_w * (idx + 0.5)
        e_h = (ev / max_y) * chart_h
        c_h = (cv / max_y) * chart_h
        e_x = cx - bar_w - 4
        c_x = cx + 4
        e_y = chart_y + chart_h - e_h
        c_y = chart_y + chart_h - c_h
        lines.append(f'  <rect x="{e_x:.1f}" y="{e_y:.1f}" width="{bar_w}" height="{e_h:.1f}" rx="4" fill="{ACCENT_SLATE}" />')
        lines.append(_text(e_x + bar_w / 2, e_y - 6, f"{ev:.2f}", 11, TEXT_MUTED, "middle", "600"))
        lines.append(f'  <rect x="{c_x:.1f}" y="{c_y:.1f}" width="{bar_w}" height="{c_h:.1f}" rx="4" fill="{ACCENT_ORANGE}" />')
        lines.append(_text(c_x + bar_w / 2, c_y - 6, f"{cv:.2f}", 11, ACCENT_GOLD, "middle", "700"))
        lines.append(_text(cx, chart_y + chart_h + 20, lbl, 12, TEXT_MAIN, "middle", "600"))

    # Right panel: Throughput & VRAM + Summary Callout
    lines.append(f'  <rect x="510" y="74" width="386" height="316" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(528, 98, "Throughput, Batch Speed & VRAM Footprint", 13, TEXT_MAIN, "start", "600"))

    pairs = [
        ("Batch=1 RPS (higher is better)", eager["single_rps"], comp["single_rps"], 320.0, "req/s", ACCENT_CYAN),
        ("Batch=32 RPS (higher is better)", eager["batched_prompts_per_sec"], comp["batched_prompts_per_sec"], 1000.0, "p/s", ACCENT_ORANGE),
        ("Peak VRAM (MB, lower is better)", eager["peak_vram_mb"], comp["peak_vram_mb"], 1300.0, "MB", ACCENT_GREEN),
    ]
    row_y = 126
    for title, ev, cv, scale_max, unit, col in pairs:
        lines.append(_text(528, row_y, title, 11.5, TEXT_MUTED, "start", "600"))
        bar_x, bar_max_w = 595, 215
        ew = min(bar_max_w, (ev / scale_max) * bar_max_w)
        cw = min(bar_max_w, (cv / scale_max) * bar_max_w)
        lines.append(_text(528, row_y + 21, "Eager", 10.5, TEXT_MUTED))
        lines.append(f'  <rect x="{bar_x}" y="{row_y + 10}" width="{ew:.1f}" height="14" rx="3" fill="{ACCENT_SLATE}" />')
        lines.append(_text(bar_x + ew + 6, row_y + 21, f"{ev:.1f} {unit}", 10.5, TEXT_MUTED, "start", "600"))

        lines.append(_text(528, row_y + 42, "Compiled", 10.5, TEXT_MAIN, "start", "600"))
        lines.append(f'  <rect x="{bar_x}" y="{row_y + 31}" width="{cw:.1f}" height="14" rx="3" fill="{col}" />')
        lines.append(_text(bar_x + cw + 6, row_y + 42, f"{cv:.1f} {unit}", 10.5, TEXT_MAIN, "start", "700"))
        row_y += 72

    speedup = parity.get("p50_speedup", eager["latency_wall_ms"]["p50_ms"] / comp["latency_wall_ms"]["p50_ms"])
    sec_m = parity.get("security_match_pct", 99.67)
    rte_m = parity.get("route_match_pct", 99.33)
    lines.append(f'  <rect x="528" y="336" width="350" height="36" rx="6" fill="{BG_CARD}" stroke="{BORDER}" />')
    lines.append(_text(703, 358, f"p50 Speedup: {speedup:.2f}x  |  Parity: {sec_m:.2f}% sec · {rte_m:.2f}% route", 11, ACCENT_GOLD, "middle", "700"))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_proxy_load_svg(report: dict[str, Any], out_path: Path) -> None:
    runs = report["proxy_load"]["runs"]
    hw = report["hardware"]["device_name"]
    n_req = report["workload"]["total_requests"]

    w, h = 920, 400
    lines = _svg_header(w, h, "GLaDOS FastAPI Proxy Load Test (Fake OpenAI Upstream)")
    lines.append(_text(28, 36, "End-to-End Proxy Load Test: Latency Quantiles & Throughput", 17, TEXT_MAIN, "start", "700"))
    lines.append(_text(28, 56, f"Compiled pipeline + FastAPI + Fake OpenAI upstream (0 ms mock delay) · {hw} · {n_req} prompts/run", 11.5, TEXT_MUTED))

    # Left panel: Overall p50 / p95 / p99 per concurrency/stream scenario
    lines.append(f'  <rect x="24" y="74" width="530" height="306" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(42, 98, "Client-Observed E2E Latency (ms, lower is better)", 13, TEXT_MAIN, "start", "600"))
    lines.append(f'  <rect x="42" y="110" width="10" height="10" rx="2" fill="{ACCENT_CYAN}" />')
    lines.append(_text(57, 119, "p50", 10.5, TEXT_MAIN))
    lines.append(f'  <rect x="96" y="110" width="10" height="10" rx="2" fill="{ACCENT_ORANGE}" />')
    lines.append(_text(111, 119, "p95", 10.5, TEXT_MAIN))
    lines.append(f'  <rect x="150" y="110" width="10" height="10" rx="2" fill="{ACCENT_RED}" />')
    lines.append(_text(165, 119, "p99", 10.5, TEXT_MAIN))

    cx0, cy0, cw, ch = 68, 138, 464, 188
    max_ms = 85.0
    for tick in (0, 20, 40, 60, 80):
        ty = cy0 + ch - (tick / max_ms) * ch
        lines.append(f'  <line x1="{cx0}" y1="{ty:.1f}" x2="{cx0 + cw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(_text(cx0 - 8, ty + 4, f"{tick}", 10.5, TEXT_MUTED, "end"))

    sla_y = cy0 + ch - (10.0 / max_ms) * ch
    lines.append(f'  <line x1="{cx0}" y1="{sla_y:.1f}" x2="{cx0 + cw}" y2="{sla_y:.1f}" stroke="{ACCENT_GREEN}" stroke-width="1.3" stroke-dasharray="4 4" />')

    group_w = cw / len(runs)
    bw = 22
    for idx, r in enumerate(runs):
        ov = r["overall_ms"]
        gx = cx0 + group_w * (idx + 0.5)
        vals = [(ov["p50_ms"], ACCENT_CYAN), (ov["p95_ms"], ACCENT_ORANGE), (ov["p99_ms"], ACCENT_RED)]
        start_x = gx - (3 * bw + 8) / 2
        for j, (val, col) in enumerate(vals):
            bh = min(ch, (val / max_ms) * ch)
            bx = start_x + j * (bw + 4)
            by = cy0 + ch - bh
            lines.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{col}" />')
            lines.append(_text(bx + bw / 2, by - 5, f"{val:.1f}", 9.5, TEXT_MAIN, "middle", "600"))
        label = ("SSE c=" if r["stream"] else "JSON c=") + str(r["concurrency"])
        lines.append(_text(gx, cy0 + ch + 18, label, 11, TEXT_MAIN, "middle", "600"))
        if r["stream"] and "ttft_200_ms" in r:
            ttft = r["ttft_200_ms"]["p50_ms"]
            lines.append(_text(gx, cy0 + ch + 33, f"TTFT p50: {ttft:.1f}ms", 9.5, ACCENT_GOLD, "middle"))
        else:
            ok_p95 = r["allowed_200_ms"]["p95_ms"]
            lines.append(_text(gx, cy0 + ch + 33, f"200 p95: {ok_p95:.1f}ms", 9.5, TEXT_MUTED, "middle"))

    # Right panel: RPS bars + 200/400 outcome split
    lines.append(f'  <rect x="570" y="74" width="326" height="306" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(588, 98, "Proxy Throughput (req/s)", 13, TEXT_MAIN, "start", "600"))

    max_rps = 160.0
    ry = 128
    for r in runs:
        label = f"{'stream=true' if r['stream'] else 'stream=false'}, c={r['concurrency']}"
        rps = r["rps"]
        rw = (rps / max_rps) * 215
        col = ACCENT_ORANGE if not r["stream"] else ACCENT_CYAN
        lines.append(_text(588, ry, label, 11, TEXT_MUTED))
        lines.append(f'  <rect x="588" y="{ry + 7}" width="{rw:.1f}" height="16" rx="4" fill="{col}" />')
        lines.append(_text(588 + rw + 8, ry + 19, f"{rps:.1f} RPS", 11, TEXT_MAIN, "start", "700"))
        ry += 50

    r0 = runs[0]
    lines.append(f'  <rect x="588" y="330" width="290" height="32" rx="6" fill="{BG_CARD}" stroke="{BORDER}" />')
    lines.append(_text(733, 350, f"Per run: {r0['http_200_count']} HTTP 200 · {r0['http_400_count']} Blocked · {r0['error_count']} Err", 10.5, ACCENT_GREEN, "middle", "600"))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_guardrail_comparison_svg(report: dict[str, Any], out_path: Path) -> None:
    runs = {r["mode"]: r for r in report["engine_runs"]}
    glados_comp_p50 = runs["compiled"]["latency_wall_ms"]["p50_ms"]
    glados_eager_p50 = runs["eager"]["latency_wall_ms"]["p50_ms"]

    # Verified published baselines (with exact hardware & scope labeled transparently)
    bars = [
        ("GLaDOS Compiled (3 tasks)", "RTX 5070 Laptop · CUDA Graphs · p50", glados_comp_p50, ACCENT_ORANGE, f"{glados_comp_p50:.2f} ms (1.0x)"),
        ("Llama-Prompt-Guard-2-22M", "NVIDIA A100 · Sec only · 512 tok [HF]", 19.30, ACCENT_CYAN, f"19.30 ms ({19.30 / glados_comp_p50:.1f}x slower)"),
        ("GLaDOS Eager (3 tasks)", "RTX 5070 Laptop · Uncompiled · p50", glados_eager_p50, ACCENT_SLATE, f"{glados_eager_p50:.2f} ms ({glados_eager_p50 / glados_comp_p50:.1f}x slower)"),
        ("Llama-Prompt-Guard-2-86M", "NVIDIA A100 · Sec only · 512 tok [HF]", 92.40, ACCENT_CYAN, f"92.40 ms ({92.40 / glados_comp_p50:.1f}x slower)"),
        ("Qwen3Guard-Gen-8B (Autoreg.)", "NVIDIA A100 · Safety only · b=1 [arXiv]", 200.0, ACCENT_RED, f"~200.0 ms ({200.0 / glados_comp_p50:.1f}x slower)"),
    ]

    w, h = 920, 360
    lines = _svg_header(w, h, "GLaDOS vs Published Guardrail & Autoregressive Judge Baselines")
    lines.append(_text(28, 36, "Per-Request Guardrail Latency: GLaDOS (3 Heads) vs. Published Baselines", 17, TEXT_MAIN, "start", "700"))
    lines.append(_text(28, 56, "Lower is better · GLaDOS runs Security + 5D Routing + PII NER in 1 pass; external models run Security/Safety only", 11.5, TEXT_MUTED))

    lines.append(f'  <rect x="24" y="72" width="872" height="248" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    bar_x0 = 278
    bar_max_w = 448
    max_val = 215.0

    y = 104
    for name, subtitle, val, col, badge in bars:
        lines.append(_text(40, y, name, 12, TEXT_MAIN, "start", "700"))
        lines.append(_text(40, y + 15, subtitle, 10, TEXT_MUTED))
        bw = max(6.0, (val / max_val) * bar_max_w)
        lines.append(f'  <rect x="{bar_x0}" y="{y - 10}" width="{bw:.1f}" height="22" rx="4" fill="{col}" />')
        lines.append(_text(bar_x0 + bw + 10, y + 5, badge, 11.5, TEXT_MAIN, "start", "700"))
        y += 45

    lines.append(_text(28, 342, "Sources: benchmarks/latency_report.json (GLaDOS); Meta HuggingFace Model Cards (Llama-Prompt-Guard-2); Qwen3Guard Technical Report (arXiv:2510.14276).", 10, TEXT_MUTED))
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_head_metrics_svg(out_path: Path) -> None:
    """Generate a 3-panel evaluation chart for Head 1, Head 2, and Head 3 from docs reports."""
    w, h = 920, 390
    lines = _svg_header(w, h, "GLaDOS Per-Head Evaluation Metrics (Security, Routing, PII NER)")
    lines.append(_text(28, 36, "Multi-Head Evaluation Metrics Across Shared mmBERT-base Pass", 17, TEXT_MAIN, "start", "700"))
    lines.append(_text(28, 56, "Held-out & curated evaluation across Head 1 (Security), Head 2 (5D Routing), and Head 3 (11-Class PII NER)", 11.5, TEXT_MUTED))

    # Panel 1: Head 1 Security (x=24..304)
    lines.append(f'  <rect x="24" y="74" width="280" height="278" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(40, 98, "Head 1: Security Classifier", 13, TEXT_MAIN, "start", "600"))
    lines.append(_text(40, 114, "3,209 test · 150 curated", 10.5, TEXT_MUTED))
    h1_bars = [
        ("Test Accuracy", 98.13, ACCENT_GREEN, "98.13%"),
        ("Prompt Inj. Recall", 97.74, ACCENT_CYAN, "97.74%"),
        ("Direct Illicit Recall", 96.11, ACCENT_CYAN, "96.11%"),
        ("Unified Dry-Run (/1)", 97.00, ACCENT_ORANGE, "97.00%"),
    ]
    y = 142
    for label, pct, col, val_str in h1_bars:
        lines.append(_text(40, y, label, 11, TEXT_MUTED))
        bw = (pct / 100.0) * 188
        lines.append(f'  <rect x="40" y="{y + 6}" width="188" height="12" rx="3" fill="{BG_CARD}" />')
        lines.append(f'  <rect x="40" y="{y + 6}" width="{bw:.1f}" height="12" rx="3" fill="{col}" />')
        lines.append(_text(236, y + 16, val_str, 10.5, TEXT_MAIN, "start", "700"))
        y += 40
    lines.append(f'  <rect x="40" y="306" width="248" height="32" rx="6" fill="{BG_CARD}" stroke="{BORDER}" />')
    lines.append(_text(164, 326, "Benign FPR: 0.47% test · 1.43% /1", 10.5, ACCENT_GOLD, "middle", "600"))

    # Panel 2: Head 2 5D Router (x=320..600)
    lines.append(f'  <rect x="320" y="74" width="280" height="278" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(336, 98, "Head 2: 5D Complexity Router", 13, TEXT_MAIN, "start", "600"))
    lines.append(_text(336, 114, "Pearson r per axis (2,800 test)", 10.5, TEXT_MUTED))
    h2_bars = [
        ("domain_knowledge", 0.9373, ACCENT_ORANGE),
        ("creativity_scope", 0.9358, ACCENT_ORANGE),
        ("reasoning", 0.9276, ACCENT_ORANGE),
        ("constraint_ct", 0.8660, ACCENT_CYAN),
        ("contextual_knowl.", 0.6823, ACCENT_SLATE),
    ]
    y = 140
    for label, r_val, col in h2_bars:
        lines.append(_text(336, y, label, 10.5, TEXT_MUTED))
        bw = r_val * 188
        lines.append(f'  <rect x="336" y="{y + 5}" width="188" height="10" rx="3" fill="{BG_CARD}" />')
        lines.append(f'  <rect x="336" y="{y + 5}" width="{bw:.1f}" height="10" rx="3" fill="{col}" />')
        lines.append(_text(532, y + 14, f"r={r_val:.3f}", 10, TEXT_MAIN, "start", "700"))
        y += 32
    lines.append(f'  <rect x="336" y="306" width="248" height="32" rx="6" fill="{BG_CARD}" stroke="{BORDER}" />')
    lines.append(_text(460, 326, "Mean r=0.870 · MAE=0.071 · 81.6% /2", 10.5, ACCENT_GOLD, "middle", "600"))

    # Panel 3: Head 3 PII NER (x=616..896)
    lines.append(f'  <rect x="616" y="74" width="280" height="278" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(632, 98, "Head 3: PII & Secret NER", 13, TEXT_MAIN, "start", "600"))
    lines.append(_text(632, 114, "Strict IOB2 Entity F1 (3,900 test)", 10.5, TEXT_MUTED))
    h3_bars = [
        ("EMAIL", 0.9577, ACCENT_GREEN),
        ("PHONE", 0.9410, ACCENT_GREEN),
        ("DOB", 0.9341, ACCENT_GREEN),
        ("IP_ADDRESS", 0.9249, ACCENT_CYAN),
        ("ADDRESS", 0.9243, ACCENT_CYAN),
        ("PERSON", 0.9208, ACCENT_CYAN),
        ("CREDIT_CARD", 0.8888, ACCENT_ORANGE),
        ("GOV_ID", 0.8658, ACCENT_ORANGE),
        ("FINANCIAL_ID", 0.7718, ACCENT_SLATE),
        ("PASSWORD", 0.7526, ACCENT_SLATE),
        ("API_KEY", 0.6617, ACCENT_RED),
    ]
    y = 130
    for label, f1, col in h3_bars:
        lines.append(_text(632, y + 7, label, 9.5, TEXT_MUTED))
        bx0 = 720
        bw = f1 * 124
        lines.append(f'  <rect x="{bx0}" y="{y}" width="124" height="8" rx="2" fill="{BG_CARD}" />')
        lines.append(f'  <rect x="{bx0}" y="{y}" width="{bw:.1f}" height="8" rx="2" fill="{col}" />')
        lines.append(_text(852, y + 7, f"{f1:.3f}", 9.5, TEXT_MAIN, "start", "700"))
        y += 15.5
    lines.append(f'  <rect x="632" y="306" width="248" height="32" rx="6" fill="{BG_CARD}" stroke="{BORDER}" />')
    lines.append(_text(756, 326, "Micro F1=0.899 · Macro=0.868 · 6.35% FPR", 10, ACCENT_GOLD, "middle", "600"))

    lines.append(_text(28, 374, "Detailed breakdowns: docs/HEAD1_SECURITY.md · docs/HEAD2_ROUTING.md · docs/HEAD3_PII.md · docs/DATASETS.md", 10.5, TEXT_MUTED))
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_sla_card_svg(report: dict[str, Any], out_path: Path) -> None:
    """Generate a Portal-inspired Companion-Cube bordered SLA & architecture hero SVG."""
    runs = {r["mode"]: r for r in report["engine_runs"]}
    comp = runs["compiled"]
    p50 = comp["latency_wall_ms"]["p50_ms"]
    p95 = comp["latency_wall_ms"]["p95_ms"]
    rps_b1 = comp["single_rps"]
    ms_b32 = comp["batched_ms_per_prompt"]
    vram_mb = comp["peak_vram_mb"]
    hw = report["hardware"]["device_name"].replace("NVIDIA GeForce ", "")

    w, h = 920, 218
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="GLaDOS SLA, Backbone, Architecture, and Performance Summary">',
        "  <defs>",
        '    <linearGradient id="portal-bridge" x1="0%" y1="0%" x2="100%" y2="0%">',
        f'      <stop offset="0%" stop-color="{PORTAL_BLUE}" stop-opacity="0.85" />',
        f'      <stop offset="50%" stop-color="{BORDER}" stop-opacity="0.55" />',
        f'      <stop offset="100%" stop-color="{PORTAL_ORANGE}" stop-opacity="0.85" />',
        "    </linearGradient>",
        '    <linearGradient id="cube-bg" x1="0%" y1="0%" x2="100%" y2="100%">',
        '      <stop offset="0%" stop-color="#0B1018" />',
        '      <stop offset="50%" stop-color="#0E131C" />',
        '      <stop offset="100%" stop-color="#11161F" />',
        "    </linearGradient>",
        "  </defs>",
        # Subtle recessed mid-edge seam channels inspired by Companion Cube panels
        f'  <rect x="6" y="6" width="{w - 12}" height="{h - 12}" rx="16" fill="url(#cube-bg)" stroke="#232E3F" stroke-width="1.5" />',
        f'  <line x1="{w / 2}" y1="6" x2="{w / 2}" y2="{h - 6}" stroke="#192230" stroke-width="2" />',
        f'  <line x1="6" y1="{h / 2}" x2="{w - 6}" y2="{h / 2}" stroke="#192230" stroke-width="2" />',
        # Subtle chamfered Companion Cube corner armor plates (TL & BL = Portal Blue trim, TR & BR = Portal Orange trim)
        '  <path d="M 14 48 L 14 20 L 20 14 L 48 14 L 48 22 L 24 22 L 22 24 L 22 48 Z" fill="#182232" stroke="#2D3D53" stroke-width="1" />',
        f'  <path d="M 14 42 L 14 20 L 20 14 L 42 14" fill="none" stroke="{PORTAL_BLUE}" stroke-width="1.6" stroke-opacity="0.7" />',
        f'  <path d="M {w - 14} 48 L {w - 14} 20 L {w - 20} 14 L {w - 48} 14 L {w - 48} 22 L {w - 24} 22 L {w - 22} 24 L {w - 22} 48 Z" fill="#182232" stroke="#2D3D53" stroke-width="1" />',
        f'  <path d="M {w - 14} 42 L {w - 14} 20 L {w - 20} 14 L {w - 42} 14" fill="none" stroke="{PORTAL_ORANGE}" stroke-width="1.6" stroke-opacity="0.7" />',
        f'  <path d="M 14 {h - 48} L 14 {h - 20} L 20 {h - 14} L 48 {h - 14} L 48 {h - 22} L 24 {h - 22} L 22 {h - 24} L 22 {h - 48} Z" fill="#182232" stroke="#2D3D53" stroke-width="1" />',
        f'  <path d="M 14 {h - 42} L 14 {h - 20} L 20 {h - 14} L 42 {h - 14}" fill="none" stroke="{PORTAL_BLUE}" stroke-width="1.6" stroke-opacity="0.7" />',
        f'  <path d="M {w - 14} {h - 48} L {w - 14} {h - 20} L {w - 20} {h - 14} L {w - 48} {h - 14} L {w - 48} {h - 22} L {w - 24} {h - 22} L {w - 22} {h - 24} L {w - 22} {h - 48} Z" fill="#182232" stroke="#2D3D53" stroke-width="1" />',
        f'  <path d="M {w - 14} {h - 42} L {w - 14} {h - 20} L {w - 20} {h - 14} L {w - 42} {h - 14}" fill="none" stroke="{PORTAL_ORANGE}" stroke-width="1.6" stroke-opacity="0.7" />',
        # Top Portal bridge + status badge
        f'  <ellipse cx="44" cy="31" rx="8" ry="12" fill="none" stroke="{PORTAL_BLUE}" stroke-width="2" />',
        f'  <ellipse cx="{w - 44}" cy="31" rx="8" ry="12" fill="none" stroke="{PORTAL_ORANGE}" stroke-width="2" />',
        f'  <line x1="60" y1="31" x2="{w - 60}" y2="31" stroke="url(#portal-bridge)" stroke-width="1.5" />',
        f'  <rect x="292" y="19" width="336" height="23" rx="11.5" fill="#131B26" stroke="#283548" stroke-width="1" />',
        _text(460, 34, f"SINGLE-PASS GATEWAY · {hw.upper()} · BF16", 10, "#9FB0C7", "middle", "700"),
    ]

    # 4 recessed bays with subtle corner notch borders
    bay_w = 202
    bay_h = 140
    bay_y = 54
    bay_xs = [32, 250, 468, 686]
    bay_accents = [PORTAL_BLUE, PORTAL_BLUE_GLOW, ACCENT_GOLD, PORTAL_ORANGE]

    for idx, (bx, accent) in enumerate(zip(bay_xs, bay_accents)):
        cx = bx + bay_w / 2
        lines.append(f'  <rect x="{bx}" y="{bay_y}" width="{bay_w}" height="{bay_h}" rx="10" fill="#131A24" stroke="#253143" stroke-width="1.2" />')
        # Subtle companion-cube beveled corner ticks inside each bay
        lines.append(f'  <path d="M {bx + 2} {bay_y + 18} L {bx + 2} {bay_y + 8} L {bx + 8} {bay_y + 2} L {bx + 18} {bay_y + 2}" fill="none" stroke="{accent}" stroke-width="1.5" stroke-opacity="0.65" />')
        lines.append(f'  <path d="M {bx + bay_w - 2} {bay_y + bay_h - 18} L {bx + bay_w - 2} {bay_y + bay_h - 8} L {bx + bay_w - 8} {bay_y + bay_h - 2} L {bx + bay_w - 18} {bay_y + bay_h - 2}" fill="none" stroke="{accent}" stroke-width="1.5" stroke-opacity="0.65" />')

        if idx == 0:
            # Target SLA radial gauge icon
            lines.append(f'  <circle cx="{cx}" cy="87" r="17" fill="#0D141F" stroke="#243247" stroke-width="3" />')
            lines.append(f'  <path d="M {cx - 14} 96 A 17 17 0 1 1 {cx + 12} 99" fill="none" stroke="{PORTAL_BLUE}" stroke-width="3" stroke-linecap="round" />')
            lines.append(f'  <line x1="{cx}" y1="87" x2="{cx + 9}" y2="78" stroke="{ACCENT_GOLD}" stroke-width="2" stroke-linecap="round" />')
            lines.append(f'  <circle cx="{cx}" cy="87" r="2.5" fill="{TEXT_MAIN}" />')
            lines.append(_text(cx, 126, "TARGET SLA (< 10 MS)", 10, TEXT_MUTED, "middle", "600"))
            lines.append(_text(cx, 152, f"{p50:.2f} ms p50", 19, PORTAL_BLUE_GLOW, "middle", "700"))
            lines.append(_text(cx, 174, f"{p95:.2f} ms p95 · Single Pass", 10.5, ACCENT_GREEN, "middle", "600"))
        elif idx == 1:
            # Multilingual encoder block icon
            lines.append(f'  <circle cx="{cx}" cy="87" r="16" fill="#0D141F" stroke="{PORTAL_BLUE_GLOW}" stroke-width="1.6" />')
            lines.append(f'  <ellipse cx="{cx}" cy="87" rx="7" ry="16" fill="none" stroke="{PORTAL_BLUE_GLOW}" stroke-width="1.1" stroke-opacity="0.85" />')
            lines.append(f'  <line x1="{cx - 15}" y1="87" x2="{cx + 15}" y2="87" stroke="{PORTAL_BLUE_GLOW}" stroke-width="1.1" stroke-opacity="0.85" />')
            lines.append(f'  <line x1="{cx - 13}" y1="80" x2="{cx + 13}" y2="80" stroke="{PORTAL_BLUE_GLOW}" stroke-width="0.9" stroke-opacity="0.6" />')
            lines.append(f'  <line x1="{cx - 13}" y1="94" x2="{cx + 13}" y2="94" stroke="{PORTAL_BLUE_GLOW}" stroke-width="0.9" stroke-opacity="0.6" />')
            lines.append(_text(cx, 126, "BACKBONE MODEL", 10, TEXT_MUTED, "middle", "600"))
            lines.append(_text(cx, 152, "mmBERT-base", 18, TEXT_MAIN, "middle", "700"))
            lines.append(_text(cx, 174, "Native Multilingual + Hindi", 10.5, "#94A3B8", "middle", "600"))
        elif idx == 2:
            # 1-to-3 Fan-out Architecture diagram icon
            lines.append(f'  <rect x="{cx - 26}" y="80" width="14" height="14" rx="3" fill="#1C2738" stroke="{PORTAL_BLUE}" stroke-width="1.4" />')
            lines.append(f'  <path d="M {cx - 12} 87 C {cx - 2} 87, {cx + 2} 73, {cx + 14} 73" fill="none" stroke="{PORTAL_BLUE_GLOW}" stroke-width="1.5" />')
            lines.append(f'  <line x1="{cx - 12}" y1="87" x2="{cx + 14}" y2="87" stroke="{ACCENT_GOLD}" stroke-width="1.5" />')
            lines.append(f'  <path d="M {cx - 12} 87 C {cx - 2} 87, {cx + 2} 101, {cx + 14} 101" fill="none" stroke="{PORTAL_ORANGE}" stroke-width="1.5" />')
            lines.append(f'  <circle cx="{cx + 18}" cy="73" r="4.5" fill="{PORTAL_BLUE_GLOW}" />')
            lines.append(f'  <circle cx="{cx + 18}" cy="87" r="4.5" fill="{ACCENT_GOLD}" />')
            lines.append(f'  <circle cx="{cx + 18}" cy="101" r="4.5" fill="{PORTAL_ORANGE}" />')
            lines.append(_text(cx, 126, "ARCHITECTURE", 10, TEXT_MUTED, "middle", "600"))
            lines.append(_text(cx, 152, "1 Pass · 3 Heads", 18, ACCENT_GOLD, "middle", "700"))
            lines.append(_text(cx, 174, "torch.compile CUDA Graphs", 10.5, "#94A3B8", "middle", "600"))
        else:
            # Throughput & VRAM pulse bars icon
            lines.append(f'  <rect x="{cx - 18}" y="93" width="6" height="10" rx="1.5" fill="{PORTAL_BLUE}" />')
            lines.append(f'  <rect x="{cx - 8}" y="86" width="6" height="17" rx="1.5" fill="#7DD3FC" />')
            lines.append(f'  <rect x="{cx + 2}" y="79" width="6" height="24" rx="1.5" fill="{ACCENT_GOLD}" />')
            lines.append(f'  <rect x="{cx + 12}" y="71" width="6" height="32" rx="1.5" fill="{PORTAL_ORANGE}" />')
            lines.append(_text(cx, 126, "COMPILED FOOTPRINT", 10, TEXT_MUTED, "middle", "600"))
            lines.append(_text(cx, 152, f"{rps_b1:.1f} req/s", 19, PORTAL_ORANGE, "middle", "700"))
            lines.append(_text(cx, 174, f"{vram_mb:.1f} MB · {ms_b32:.2f} ms/p (b=32)", 10.5, "#94A3B8", "middle", "600"))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SVG latency charts from latency_report.json")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_IMG_DIR)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p1 = args.out_dir / "latency_eager_vs_compiled.svg"
    p2 = args.out_dir / "proxy_load_benchmarks.svg"
    p3 = args.out_dir / "guardrail_comparison.svg"
    p4 = args.out_dir / "head_metrics.svg"
    p5 = args.out_dir / "sla_card.svg"

    generate_eager_vs_compiled_svg(report, p1)
    generate_proxy_load_svg(report, p2)
    generate_guardrail_comparison_svg(report, p3)
    generate_head_metrics_svg(p4)
    generate_sla_card_svg(report, p5)
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}\n- {p4}\n- {p5}")


if __name__ == "__main__":
    main()
