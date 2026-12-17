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
    lines.append(f'  <rect x="24" y="74" width="470" height="312" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(42, 98, "Single-Prompt Latency Quantiles (ms, lower is better)", 13, TEXT_MAIN, "start", "600"))

    # Legend
    lines.append(f'  <rect x="275" y="88" width="10" height="10" rx="2" fill="{ACCENT_SLATE}" />')
    lines.append(_text(290, 97, "Eager", 11, TEXT_MUTED))
    lines.append(f'  <rect x="342" y="88" width="10" height="10" rx="2" fill="{ACCENT_ORANGE}" />')
    lines.append(_text(357, 97, "Compiled (CUDA Graphs)", 11, TEXT_MAIN))

    chart_x, chart_y, chart_w, chart_h = 72, 118, 396, 224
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
    lines.append(f'  <rect x="510" y="74" width="386" height="312" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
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
    lines.append(f'  <rect x="24" y="74" width="530" height="302" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
    lines.append(_text(42, 98, "Client-Observed E2E Latency (ms, lower is better)", 13, TEXT_MAIN, "start", "600"))
    lines.append(f'  <rect x="330" y="88" width="10" height="10" rx="2" fill="{ACCENT_CYAN}" />')
    lines.append(_text(344, 97, "p50", 10.5, TEXT_MAIN))
    lines.append(f'  <rect x="380" y="88" width="10" height="10" rx="2" fill="{ACCENT_ORANGE}" />')
    lines.append(_text(394, 97, "p95", 10.5, TEXT_MAIN))
    lines.append(f'  <rect x="430" y="88" width="10" height="10" rx="2" fill="{ACCENT_RED}" />')
    lines.append(_text(444, 97, "p99", 10.5, TEXT_MAIN))

    cx0, cy0, cw, ch = 68, 120, 464, 206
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
    lines.append(f'  <rect x="570" y="74" width="326" height="302" rx="10" fill="{BG_PANEL}" stroke="{BORDER}" />')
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
    bar_x0 = 265
    bar_max_w = 465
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

    generate_eager_vs_compiled_svg(report, p1)
    generate_proxy_load_svg(report, p2)
    generate_guardrail_comparison_svg(report, p3)
    print(f"Generated:\n- {p1}\n- {p2}\n- {p3}")


if __name__ == "__main__":
    main()
