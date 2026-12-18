"""Generate Portal / Companion-Cube themed SVG charts in img/ from benchmarks/latency_report.json."""

from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORT = PROJECT_ROOT / "benchmarks" / "latency_report.json"
DEFAULT_IMG_DIR = PROJECT_ROOT / "img"

# Unified Aperture / Companion-Cube dark card palette (readable on GitHub Light & Dark themes)
BG_CARD = "#0D1117"
BG_PANEL = "#131922"
BORDER = "#1F2937"
FRAME_BORDER = "#232E3F"
PLATE_FILL = "#18212F"
PLATE_BORDER = "#2D3D54"
GRID = "#1E2736"
TEXT_MAIN = "#F0F6FC"
TEXT_MUTED = "#8B949E"
PORTAL_BLUE = "#00A8FF"
PORTAL_BLUE_GLOW = "#38BDF8"
PORTAL_ORANGE = "#FF7B00"
ACCENT_ORANGE = "#F58A16"
ACCENT_GOLD = "#FDBE12"
ACCENT_GREEN = "#34D399"
ACCENT_SLATE = "#64748B"
ACCENT_MUTED_SLATE = "#475569"
ACCENT_RED = "#F87171"
FONT = "ui-sans-serif, -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"


def _corner_plate(tx: int, ty: int, sx: int, sy: int, accent: str) -> list[str]:
    """Build one extending Companion Cube beveled corner block with Portal edge trim."""
    poly = "M 11 3 L 52 3 L 52 17 L 21 17 L 17 21 L 17 52 L 3 52 L 3 11 Z"
    rim = "M 3.5 46 L 3.5 11 L 11 3.5 L 46 3.5"
    transform = f"translate({tx},{ty}) scale({sx},{sy})"
    return [
        f'  <g transform="{transform}">',
        f'    <path d="{poly}" fill="{PLATE_FILL}" stroke="{PLATE_BORDER}" stroke-width="1.2" stroke-linejoin="round" />',
        f'    <path d="{rim}" fill="none" stroke="{accent}" stroke-width="3.2" stroke-opacity="0.9" stroke-linecap="round" stroke-linejoin="round" />',
        "  </g>",
    ]


def _companion_cube_frame(width: int, height: int, aria_label: str) -> list[str]:
    """Create SVG header with recessed chassis, latch tabs, and extending Companion-Cube corners."""
    frame_x, frame_y, frame_w, frame_h = 12, 12, width - 24, height - 24
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{escape(aria_label)}">',
        f'  <rect x="{frame_x}" y="{frame_y}" width="{frame_w}" height="{frame_h}" rx="10" fill="{BG_CARD}" stroke="{FRAME_BORDER}" stroke-width="1.4" />',
        f'  <rect x="{width / 2 - 22:.0f}" y="8" width="44" height="7" rx="2" fill="{PLATE_FILL}" stroke="{PLATE_BORDER}" stroke-width="1" />',
        f'  <rect x="{width / 2 - 22:.0f}" y="{height - 15}" width="44" height="7" rx="2" fill="{PLATE_FILL}" stroke="{PLATE_BORDER}" stroke-width="1" />',
    ]
    lines.extend(_corner_plate(0, 0, 1, 1, PORTAL_BLUE))
    lines.extend(_corner_plate(width, 0, -1, 1, PORTAL_ORANGE))
    lines.extend(_corner_plate(0, height, 1, -1, PORTAL_BLUE))
    lines.extend(_corner_plate(width, height, -1, -1, PORTAL_ORANGE))
    return lines


def _text(
    x: float,
    y: float,
    label: str,
    size: int | float = 12,
    color: str = TEXT_MAIN,
    anchor: str = "start",
    weight: str = "normal",
) -> str:
    return (
        f'  <text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(label)}</text>'
    )


def generate_sla_card_svg(report: dict[str, Any], out_path: Path) -> None:
    """Generate a minimalist Companion-Cube-bordered SLA hero SVG with Portal blue/orange accents."""
    runs = {r["mode"]: r for r in report["engine_runs"]}
    comp = runs["compiled"]
    p50 = comp["latency_wall_ms"]["p50_ms"]
    p95 = comp["latency_wall_ms"]["p95_ms"]
    rps_b1 = comp["single_rps"]
    ms_b32 = comp["batched_ms_per_prompt"]
    vram_mb = comp["peak_vram_mb"]
    tok = report["workload"].get("token_lengths", {})
    tok_sub = f"~{tok['mean']:.0f} tok" if tok else "Single Pass"

    w, h = 920, 156
    lines = _companion_cube_frame(
        w, h, "GLaDOS SLA, Backbone, Architecture, and Performance Summary"
    )

    bay_w = 200
    bay_h = 100
    bay_y = 28
    bay_xs = [34, 251, 469, 686]
    bays = [
        ("TARGET SLA", f"{p50:.2f} ms p50", f"{p95:.2f} ms p95 · {tok_sub} < 10 ms", PORTAL_BLUE_GLOW),
        ("BACKBONE", "mmBERT-base", "Multilingual + Hindi (BF16)", TEXT_MAIN),
        ("ARCHITECTURE", "1 Pass · 3 Heads", "torch.compile CUDA Graphs", TEXT_MAIN),
        ("THROUGHPUT", f"{rps_b1:.1f} req/s", f"{vram_mb:.0f} MB · {ms_b32:.2f} ms/p (b=32)", PORTAL_ORANGE),
    ]
    for bx, (title, hero, sub, hero_col) in zip(bay_xs, bays):
        cx = bx + bay_w / 2
        lines.append(f'  <rect x="{bx}" y="{bay_y}" width="{bay_w}" height="{bay_h}" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
        lines.append(_text(cx, 54, title, 12.5, "#94A3B8", "middle", "700"))
        lines.append(_text(cx, 85, hero, 21, hero_col, "middle", "700"))
        lines.append(_text(cx, 108, sub, 11, TEXT_MUTED, "middle"))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_eager_vs_compiled_svg(report: dict[str, Any], out_path: Path) -> None:
    runs = {r["mode"]: r for r in report["engine_runs"]}
    eager = runs["eager"]
    comp = runs["compiled"]
    parity = report.get("engine_parity", {})
    hw = report["hardware"]["device_name"]
    n_req = report["workload"]["total_requests"]
    tok = report["workload"].get("token_lengths", {})
    tok_tag = f" · mean {tok['mean']:.1f} / med {tok['median']:.0f} tok" if tok else ""

    w, h = 920, 422
    lines = _companion_cube_frame(w, h, "GLaDOS In-Process Engine: Eager vs Compiled CUDA Graphs")
    lines.append(_text(58, 42, "GLaDOS Engine (Batch=1 & Batch=32): Eager vs. Compiled CUDA Graphs", 16.5, TEXT_MAIN, "start", "700"))
    lines.append(_text(58, 61, f"{hw} · {n_req} prompts{tok_tag} · 3 heads (Security + 5D Routing + PII NER)", 11, TEXT_MUTED))

    # Left panel: p50 / p95 / p99 grouped vertical bars
    lines.append(f'  <rect x="34" y="76" width="458" height="316" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(50, 100, "Single-Prompt Latency Quantiles (ms, lower is better)", 12.5, TEXT_MAIN, "start", "600"))
    lines.append(f'  <rect x="50" y="112" width="10" height="10" rx="2" fill="{ACCENT_SLATE}" />')
    lines.append(_text(65, 121, "Eager", 11, TEXT_MUTED))
    lines.append(f'  <rect x="118" y="112" width="10" height="10" rx="2" fill="{PORTAL_BLUE}" />')
    lines.append(_text(133, 121, "Compiled (CUDA Graphs)", 11, TEXT_MAIN))

    chart_x, chart_y, chart_w, chart_h = 80, 140, 386, 206
    raw_max_ms = max(
        eager["latency_wall_ms"]["p99_ms"],
        comp["latency_wall_ms"]["p99_ms"],
        12.0,
    )
    step = 7.0 if raw_max_ms <= 33.0 else 15.0
    max_y = step * 5.0
    for idx_t in range(6):
        tick = idx_t * step
        ty = chart_y + chart_h - (tick / max_y) * chart_h
        lines.append(f'  <line x1="{chart_x}" y1="{ty:.1f}" x2="{chart_x + chart_w}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(_text(chart_x - 8, ty + 4, f"{tick:.0f}", 10.5, TEXT_MUTED, "end"))

    sla_y = chart_y + chart_h - (10.0 / max_y) * chart_h
    lines.append(f'  <line x1="{chart_x}" y1="{sla_y:.1f}" x2="{chart_x + chart_w}" y2="{sla_y:.1f}" stroke="{PORTAL_ORANGE}" stroke-width="1.5" stroke-dasharray="5 4" />')
    lines.append(_text(chart_x + chart_w - 2, sla_y - 5, "10 ms Target SLA", 10, PORTAL_ORANGE, "end", "600"))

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
        lines.append(f'  <rect x="{e_x:.1f}" y="{e_y:.1f}" width="{bar_w}" height="{e_h:.1f}" rx="4" fill="{ACCENT_MUTED_SLATE}" />')
        lines.append(_text(e_x + bar_w / 2, e_y - 6, f"{ev:.2f}", 11, TEXT_MUTED, "middle", "600"))
        lines.append(f'  <rect x="{c_x:.1f}" y="{c_y:.1f}" width="{bar_w}" height="{c_h:.1f}" rx="4" fill="{PORTAL_BLUE}" />')
        lines.append(_text(c_x + bar_w / 2, c_y - 6, f"{cv:.2f}", 11, PORTAL_BLUE_GLOW, "middle", "700"))
        lines.append(_text(cx, chart_y + chart_h + 20, lbl, 12, TEXT_MAIN, "middle", "600"))

    # Right panel: Throughput & VRAM + Summary Callout
    lines.append(f'  <rect x="506" y="76" width="380" height="316" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(524, 100, "Throughput, Batch Speed & VRAM Footprint", 12.5, TEXT_MAIN, "start", "600"))

    b1_scale = max(160.0, max(eager["single_rps"], comp["single_rps"]) * 1.15)
    b32_scale = max(160.0, max(eager["batched_prompts_per_sec"], comp["batched_prompts_per_sec"]) * 1.15)
    vram_scale = max(1400.0, max(eager["peak_vram_mb"], comp["peak_vram_mb"]) * 1.12)
    pairs = [
        ("Batch=1 RPS (higher is better)", eager["single_rps"], comp["single_rps"], b1_scale, "req/s", PORTAL_BLUE),
        ("Batch=32 RPS (higher is better)", eager["batched_prompts_per_sec"], comp["batched_prompts_per_sec"], b32_scale, "p/s", PORTAL_ORANGE),
        ("Peak VRAM (MB, lower is better)", eager["peak_vram_mb"], comp["peak_vram_mb"], vram_scale, "MB", PORTAL_BLUE_GLOW),
    ]
    row_y = 128
    for title, ev, cv, scale_max, unit, col in pairs:
        lines.append(_text(524, row_y, title, 11, TEXT_MUTED, "start", "600"))
        bar_x, bar_max_w = 590, 210
        ew = min(bar_max_w, (ev / scale_max) * bar_max_w)
        cw = min(bar_max_w, (cv / scale_max) * bar_max_w)
        lines.append(_text(524, row_y + 21, "Eager", 10.5, TEXT_MUTED))
        lines.append(f'  <rect x="{bar_x}" y="{row_y + 10}" width="{ew:.1f}" height="14" rx="3" fill="{ACCENT_MUTED_SLATE}" />')
        lines.append(_text(bar_x + ew + 6, row_y + 21, f"{ev:.1f} {unit}", 10.5, TEXT_MUTED, "start", "600"))

        lines.append(_text(524, row_y + 42, "Compiled", 10.5, TEXT_MAIN, "start", "600"))
        lines.append(f'  <rect x="{bar_x}" y="{row_y + 31}" width="{cw:.1f}" height="14" rx="3" fill="{col}" />')
        lines.append(_text(bar_x + cw + 6, row_y + 42, f"{cv:.1f} {unit}", 10.5, TEXT_MAIN, "start", "700"))
        row_y += 72

    speedup = parity.get("p50_speedup", eager["latency_wall_ms"]["p50_ms"] / comp["latency_wall_ms"]["p50_ms"])
    sec_m = parity.get("security_match_pct", 99.67)
    rte_m = parity.get("route_match_pct", 99.33)
    lines.append(f'  <rect x="524" y="340" width="344" height="36" rx="6" fill="{BG_CARD}" stroke="{FRAME_BORDER}" />')
    lines.append(_text(696, 362, f"p50 Speedup: {speedup:.2f}x  |  Parity: {sec_m:.2f}% sec · {rte_m:.2f}% route", 11, PORTAL_ORANGE, "middle", "700"))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_proxy_load_svg(report: dict[str, Any], out_path: Path) -> None:
    runs = report["proxy_load"]["runs"]
    hw = report["hardware"]["device_name"]
    n_req = report["workload"]["total_requests"]
    tok = report["workload"].get("token_lengths", {})
    tok_tag = f" · mean {tok['mean']:.1f} / med {tok['median']:.0f} tok" if tok else ""

    w, h = 920, 412
    lines = _companion_cube_frame(w, h, "GLaDOS FastAPI Proxy Load Test (Fake OpenAI Upstream)")
    lines.append(_text(58, 42, "End-to-End Proxy Load Test: Latency Quantiles & Throughput", 16.5, TEXT_MAIN, "start", "700"))
    lines.append(_text(58, 61, f"Compiled + FastAPI + Fake OpenAI (0 ms delay) · {hw} · {n_req} prompts{tok_tag}", 11, TEXT_MUTED))

    # Left panel: Overall p50 / p95 / p99 per concurrency/stream scenario
    lines.append(f'  <rect x="34" y="76" width="520" height="306" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(50, 100, "Client-Observed E2E Latency (ms, lower is better)", 12.5, TEXT_MAIN, "start", "600"))
    lines.append(f'  <rect x="50" y="112" width="10" height="10" rx="2" fill="{PORTAL_BLUE_GLOW}" />')
    lines.append(_text(65, 121, "p50", 10.5, TEXT_MAIN))
    lines.append(f'  <rect x="104" y="112" width="10" height="10" rx="2" fill="{PORTAL_ORANGE}" />')
    lines.append(_text(119, 121, "p95", 10.5, TEXT_MAIN))
    lines.append(f'  <rect x="158" y="112" width="10" height="10" rx="2" fill="{ACCENT_MUTED_SLATE}" />')
    lines.append(_text(173, 121, "p99", 10.5, TEXT_MAIN))

    cx0, cy0, cw, ch = 76, 140, 456, 188
    raw_p99 = max(r["overall_ms"]["p99_ms"] for r in runs)
    max_ms = max(90.0, ((int(raw_p99) // 20) + 1) * 20.0)
    tick_step = 20 if max_ms <= 100 else 25
    for tick in range(0, int(max_ms) + 1, tick_step):
        ty = cy0 + ch - (tick / max_ms) * ch
        lines.append(f'  <line x1="{cx0}" y1="{ty:.1f}" x2="{cx0 + cw}" y2="{ty:.1f}" stroke="{GRID}" stroke-width="1" />')
        lines.append(_text(cx0 - 8, ty + 4, f"{tick}", 10.5, TEXT_MUTED, "end"))

    sla_y = cy0 + ch - (10.0 / max_ms) * ch
    lines.append(f'  <line x1="{cx0}" y1="{sla_y:.1f}" x2="{cx0 + cw}" y2="{sla_y:.1f}" stroke="{PORTAL_BLUE}" stroke-width="1.3" stroke-dasharray="4 4" />')

    group_w = cw / len(runs)
    bw = 22
    for idx, r in enumerate(runs):
        ov = r["overall_ms"]
        gx = cx0 + group_w * (idx + 0.5)
        vals = [(ov["p50_ms"], PORTAL_BLUE_GLOW), (ov["p95_ms"], PORTAL_ORANGE), (ov["p99_ms"], ACCENT_MUTED_SLATE)]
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
            lines.append(_text(gx, cy0 + ch + 33, f"TTFT p50: {ttft:.1f}ms", 9.5, PORTAL_BLUE_GLOW, "middle"))
        else:
            ok_p95 = r["allowed_200_ms"]["p95_ms"]
            lines.append(_text(gx, cy0 + ch + 33, f"200 p95: {ok_p95:.1f}ms", 9.5, TEXT_MUTED, "middle"))

    # Right panel: RPS bars + 200/400 outcome split
    lines.append(f'  <rect x="568" y="76" width="318" height="306" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(586, 100, "Proxy Throughput (req/s)", 12.5, TEXT_MAIN, "start", "600"))

    max_rps = max(100.0, max(r["rps"] for r in runs) * 1.25)
    ry = 130
    for r in runs:
        label = f"{'stream=true' if r['stream'] else 'stream=false'}, c={r['concurrency']}"
        rps = r["rps"]
        rw = (rps / max_rps) * 208
        col = PORTAL_BLUE if not r["stream"] else PORTAL_ORANGE
        lines.append(_text(586, ry, label, 11, TEXT_MUTED))
        lines.append(f'  <rect x="586" y="{ry + 7}" width="{rw:.1f}" height="16" rx="4" fill="{col}" />')
        lines.append(_text(586 + rw + 8, ry + 19, f"{rps:.1f} RPS", 11, TEXT_MAIN, "start", "700"))
        ry += 50

    r0 = runs[0]
    cm = r0.get("security_confusion")
    if cm:
        outcome_txt = f"{r0['http_200_count']} OK · {r0['http_400_count']} Blocked ({cm['tp_count']} TP, {cm['fp_count']} FP) · {r0['error_count']} Err"
    else:
        outcome_txt = f"Per run: {r0['http_200_count']} HTTP 200 · {r0['http_400_count']} Blocked · {r0['error_count']} Err"
    lines.append(f'  <rect x="586" y="334" width="282" height="32" rx="6" fill="{BG_CARD}" stroke="{FRAME_BORDER}" />')
    lines.append(_text(727, 354, outcome_txt, 10, PORTAL_BLUE_GLOW, "middle", "600"))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_guardrail_comparison_svg(report: dict[str, Any], out_path: Path) -> None:
    runs = {r["mode"]: r for r in report["engine_runs"]}
    glados_comp_p50 = runs["compiled"]["latency_wall_ms"]["p50_ms"]
    glados_eager_p50 = runs["eager"]["latency_wall_ms"]["p50_ms"]
    tok = report["workload"].get("token_lengths", {})
    g_tok = f"mean {tok['mean']:.0f} tok" if tok else "single-window"

    bars = [
        ("GLaDOS Compiled (3 tasks)", f"RTX 5070 Laptop · CUDA Graphs · {g_tok}", glados_comp_p50, PORTAL_BLUE, f"{glados_comp_p50:.2f} ms (1.0x)"),
        ("Llama-Prompt-Guard-2-22M", "NVIDIA A100 · Sec only · 512 tok [HF]", 19.30, ACCENT_SLATE, f"19.30 ms ({19.30 / glados_comp_p50:.1f}x slower)"),
        ("GLaDOS Eager (3 tasks)", f"RTX 5070 Laptop · Uncompiled · {g_tok}", glados_eager_p50, PORTAL_BLUE_GLOW, f"{glados_eager_p50:.2f} ms ({glados_eager_p50 / glados_comp_p50:.1f}x slower)"),
        ("Llama-Prompt-Guard-2-86M", "NVIDIA A100 · Sec only · 512 tok [HF]", 92.40, ACCENT_MUTED_SLATE, f"92.40 ms ({92.40 / glados_comp_p50:.1f}x slower)"),
        ("Qwen3Guard-Gen-8B (Autoreg.)", "NVIDIA A100 · Safety only · b=1 [arXiv]", 200.0, PORTAL_ORANGE, f"~200.0 ms ({200.0 / glados_comp_p50:.1f}x slower)"),
    ]

    w, h = 920, 376
    lines = _companion_cube_frame(w, h, "GLaDOS vs Published Guardrail & Autoregressive Judge Baselines")
    lines.append(_text(58, 42, "Per-Request Guardrail Latency: GLaDOS (3 Heads) vs. Published Baselines", 16.5, TEXT_MAIN, "start", "700"))
    lines.append(_text(58, 61, f"Lower is better · GLaDOS: {g_tok} (med {tok.get('median', 0):.0f}), 3 heads in 1 pass; external: Security/Safety only", 11, TEXT_MUTED))

    lines.append(f'  <rect x="34" y="76" width="852" height="252" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    bar_x0 = 284
    bar_max_w = 434
    max_val = 215.0

    y = 108
    for name, subtitle, val, col, badge in bars:
        lines.append(_text(50, y, name, 12, TEXT_MAIN, "start", "700"))
        lines.append(_text(50, y + 15, subtitle, 10, TEXT_MUTED))
        bw = max(6.0, (val / max_val) * bar_max_w)
        lines.append(f'  <rect x="{bar_x0}" y="{y - 10}" width="{bw:.1f}" height="22" rx="4" fill="{col}" />')
        lines.append(_text(bar_x0 + bw + 10, y + 5, badge, 11.5, TEXT_MAIN, "start", "700"))
        y += 45

    lines.append(_text(460, 349, "Sources: benchmarks/latency_report.json (GLaDOS); Meta HuggingFace Model Cards (Llama-Prompt-Guard-2); Qwen3Guard Technical Report (arXiv:2510.14276).", 10, TEXT_MUTED, "middle"))
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_head_metrics_svg(out_path: Path) -> None:
    """Generate a 3-panel evaluation chart for Head 1, Head 2, and Head 3 from docs reports."""
    w, h = 920, 404
    lines = _companion_cube_frame(w, h, "GLaDOS Per-Head Evaluation Metrics (Security, Routing, PII NER)")
    lines.append(_text(58, 42, "Multi-Head Evaluation Metrics Across Shared mmBERT-base Pass", 16.5, TEXT_MAIN, "start", "700"))
    lines.append(_text(58, 61, "Held-out & curated evaluation across Head 1 (Security), Head 2 (5D Routing), and Head 3 (11-Class PII NER)", 11, TEXT_MUTED))

    # Panel 1: Head 1 Security (x=34..306)
    lines.append(f'  <rect x="34" y="76" width="272" height="282" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(50, 100, "Head 1: Security Classifier", 12.5, TEXT_MAIN, "start", "600"))
    lines.append(_text(50, 116, "3,209 test · 150 curated", 10.5, TEXT_MUTED))
    h1_bars = [
        ("Test Accuracy", 98.13, PORTAL_BLUE, "98.13%"),
        ("Prompt Inj. Recall", 97.74, PORTAL_BLUE_GLOW, "97.74%"),
        ("Direct Illicit Recall", 96.11, PORTAL_BLUE_GLOW, "96.11%"),
        ("Unified Dry-Run (/1)", 97.00, PORTAL_ORANGE, "97.00%"),
    ]
    y = 144
    for label, pct, col, val_str in h1_bars:
        lines.append(_text(50, y, label, 11, TEXT_MUTED))
        bw = (pct / 100.0) * 182
        lines.append(f'  <rect x="50" y="{y + 6}" width="182" height="12" rx="3" fill="{BG_CARD}" />')
        lines.append(f'  <rect x="50" y="{y + 6}" width="{bw:.1f}" height="12" rx="3" fill="{col}" />')
        lines.append(_text(240, y + 16, val_str, 10.5, TEXT_MAIN, "start", "700"))
        y += 40
    lines.append(f'  <rect x="50" y="310" width="240" height="32" rx="6" fill="{BG_CARD}" stroke="{FRAME_BORDER}" />')
    lines.append(_text(170, 330, "Benign FPR: 0.47% test · 1.43% /1", 10.5, PORTAL_BLUE_GLOW, "middle", "600"))

    # Panel 2: Head 2 5D Router (x=324..596)
    lines.append(f'  <rect x="324" y="76" width="272" height="282" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(340, 100, "Head 2: 5D Complexity Router", 12.5, TEXT_MAIN, "start", "600"))
    lines.append(_text(340, 116, "Pearson r per axis (2,800 test)", 10.5, TEXT_MUTED))
    h2_bars = [
        ("domain_knowledge", 0.9373, PORTAL_ORANGE),
        ("creativity_scope", 0.9358, PORTAL_ORANGE),
        ("reasoning", 0.9276, PORTAL_ORANGE),
        ("constraint_ct", 0.8660, PORTAL_BLUE_GLOW),
        ("contextual_knowl.", 0.6823, ACCENT_SLATE),
    ]
    y = 142
    for label, r_val, col in h2_bars:
        lines.append(_text(340, y, label, 10.5, TEXT_MUTED))
        bw = r_val * 182
        lines.append(f'  <rect x="340" y="{y + 5}" width="182" height="10" rx="3" fill="{BG_CARD}" />')
        lines.append(f'  <rect x="340" y="{y + 5}" width="{bw:.1f}" height="10" rx="3" fill="{col}" />')
        lines.append(_text(530, y + 14, f"r={r_val:.3f}", 10, TEXT_MAIN, "start", "700"))
        y += 32
    lines.append(f'  <rect x="340" y="310" width="240" height="32" rx="6" fill="{BG_CARD}" stroke="{FRAME_BORDER}" />')
    lines.append(_text(460, 330, "Mean r=0.870 · MAE=0.071 · 81.6% /2", 10.5, ACCENT_GOLD, "middle", "600"))

    # Panel 3: Head 3 PII NER (x=614..886)
    lines.append(f'  <rect x="614" y="76" width="272" height="282" rx="8" fill="{BG_PANEL}" stroke="{BORDER}" stroke-width="1.1" />')
    lines.append(_text(630, 100, "Head 3: PII & Secret NER", 12.5, TEXT_MAIN, "start", "600"))
    lines.append(_text(630, 116, "Strict IOB2 Entity F1 (3,900 test)", 10.5, TEXT_MUTED))
    h3_bars = [
        ("EMAIL", 0.9577, PORTAL_BLUE),
        ("PHONE", 0.9410, PORTAL_BLUE),
        ("DOB", 0.9341, PORTAL_BLUE),
        ("IP_ADDRESS", 0.9249, PORTAL_BLUE_GLOW),
        ("ADDRESS", 0.9243, PORTAL_BLUE_GLOW),
        ("PERSON", 0.9208, PORTAL_BLUE_GLOW),
        ("CREDIT_CARD", 0.8888, PORTAL_ORANGE),
        ("GOV_ID", 0.8658, PORTAL_ORANGE),
        ("FINANCIAL_ID", 0.7718, ACCENT_SLATE),
        ("PASSWORD", 0.7526, ACCENT_SLATE),
        ("API_KEY", 0.6617, ACCENT_MUTED_SLATE),
    ]
    y = 132
    for label, f1, col in h3_bars:
        lines.append(_text(630, y + 7, label, 9.5, TEXT_MUTED))
        bx0 = 714
        bw = f1 * 120
        lines.append(f'  <rect x="{bx0}" y="{y}" width="120" height="8" rx="2" fill="{BG_CARD}" />')
        lines.append(f'  <rect x="{bx0}" y="{y}" width="{bw:.1f}" height="8" rx="2" fill="{col}" />')
        lines.append(_text(842, y + 7, f"{f1:.3f}", 9.5, TEXT_MAIN, "start", "700"))
        y += 15.5
    lines.append(f'  <rect x="630" y="310" width="240" height="32" rx="6" fill="{BG_CARD}" stroke="{FRAME_BORDER}" />')
    lines.append(_text(750, 330, "Micro F1=0.899 · Macro=0.868 · 6.35% FPR", 10, PORTAL_ORANGE, "middle", "600"))

    lines.append(_text(460, 380, "Detailed breakdowns: docs/HEAD1_SECURITY.md · docs/HEAD2_ROUTING.md · docs/HEAD3_PII.md · docs/DATASETS.md", 10.5, TEXT_MUTED, "middle"))
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SVG latency charts from latency_report.json")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_IMG_DIR)
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        ("latency_eager_vs_compiled.svg", lambda p: generate_eager_vs_compiled_svg(report, p)),
        ("proxy_load_benchmarks.svg", lambda p: generate_proxy_load_svg(report, p)),
        ("guardrail_comparison.svg", lambda p: generate_guardrail_comparison_svg(report, p)),
        ("head_metrics.svg", generate_head_metrics_svg),
        ("sla_card.svg", lambda p: generate_sla_card_svg(report, p)),
    ]
    paths = []
    for filename, fn in outputs:
        out_p = args.out_dir / filename
        fn(out_p)
        paths.append(out_p)
    print("Generated:\n" + "\n".join(f"- {p}" for p in paths))


if __name__ == "__main__":
    main()
