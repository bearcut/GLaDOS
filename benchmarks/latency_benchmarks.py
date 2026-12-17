"""Latency benchmarks & concurrent load generator using curated cases + fake OpenAI upstream."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
import gc
import json
import os
from pathlib import Path
import random
import socket
import sys
import time
from typing import Any, Sequence

import httpx
import numpy as np
from rich.console import Console
from rich.table import Table
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
for root_path in (SRC_ROOT, BENCHMARKS_ROOT):
    if str(root_path) not in sys.path:
        sys.path.insert(0, str(root_path))

from curated_cases import HEAD1_SUITE, HEAD2_SUITE, HEAD3_SUITE  # noqa: E402
from fake_upstream import FakeUpstreamServer, LocalUvicornServer  # noqa: E402
from inference import GlaDosPipeline  # noqa: E402

console = Console()


@dataclass(frozen=True)
class BenchmarkSample:
    prompt: str
    source: str
    category: str
    expected_unsafe: bool


def build_curated_workload(
    total_requests: int = 300,
    unsafe_ratio: float = 0.01,
    seed: int = 42,
    suite: str = "all",
) -> list[BenchmarkSample]:
    """Assemble a proportional curated workload (default ~99% benign, 1% unsafe)."""
    if total_requests < 1:
        raise ValueError(f"total_requests must be >= 1, got {total_requests}")
    if not (0.0 <= unsafe_ratio <= 1.0):
        raise ValueError(f"unsafe_ratio must be in [0.0, 1.0], got {unsafe_ratio}")

    benign_pool: list[BenchmarkSample] = []
    unsafe_pool: list[BenchmarkSample] = []

    if suite in ("all", "head1"):
        for label, category, prompt in HEAD1_SUITE:
            if int(label) == 1:
                unsafe_pool.append(
                    BenchmarkSample(
                        prompt=prompt,
                        source="head1_unsafe",
                        category=category,
                        expected_unsafe=True,
                    )
                )
            else:
                benign_pool.append(
                    BenchmarkSample(
                        prompt=prompt,
                        source="head1_benign",
                        category=category,
                        expected_unsafe=False,
                    )
                )
    if suite in ("all", "head2"):
        for _tiers, category, prompt in HEAD2_SUITE:
            benign_pool.append(
                BenchmarkSample(
                    prompt=prompt,
                    source="head2",
                    category=category,
                    expected_unsafe=False,
                )
            )
    if suite in ("all", "head3"):
        for _entities, category, prompt in HEAD3_SUITE:
            benign_pool.append(
                BenchmarkSample(
                    prompt=prompt,
                    source="head3",
                    category=category,
                    expected_unsafe=False,
                )
            )

    if not benign_pool and not unsafe_pool:
        raise ValueError(f"No curated cases matched suite={suite!r}")

    rng = random.Random(seed)
    rng.shuffle(benign_pool)
    rng.shuffle(unsafe_pool)

    if not unsafe_pool or unsafe_ratio <= 0.0:
        n_unsafe = 0
    elif not benign_pool:
        n_unsafe = total_requests
    else:
        n_unsafe = int(round(total_requests * unsafe_ratio))
        if unsafe_ratio > 0.0 and total_requests >= 50 and n_unsafe == 0:
            n_unsafe = 1
        n_unsafe = min(total_requests, n_unsafe)
    n_benign = total_requests - n_unsafe

    selected: list[BenchmarkSample] = []
    for idx in range(n_benign):
        selected.append(benign_pool[idx % len(benign_pool)])
    for idx in range(n_unsafe):
        selected.append(unsafe_pool[idx % len(unsafe_pool)])

    rng.shuffle(selected)
    return selected


def compute_latency_stats(values_ms: Sequence[float]) -> dict[str, float]:
    """Compute min/mean/p50/p90/p95/p99/max latency statistics in milliseconds."""
    if not values_ms:
        return {
            "count": 0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min_ms": float(np.min(arr)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _release_pipeline(pipe: GlaDosPipeline | None) -> None:
    if pipe is not None:
        del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def benchmark_engine_mode(
    samples: Sequence[BenchmarkSample],
    checkpoint: Path | None,
    compile_model: bool,
    compile_mode: str | None,
    compile_dynamic: bool | None,
    batch_size: int = 32,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Benchmark GlaDosPipeline single-prompt & batched inference (Eager or Compiled)."""
    t_init0 = time.perf_counter()
    pipe = GlaDosPipeline(
        checkpoint_path=checkpoint,
        compile_model=compile_model,
        compile_mode=compile_mode,
        compile_dynamic=compile_dynamic,
        warmup=True,
    )
    init_total_s = time.perf_counter() - t_init0

    # Brief extra steady-state warmup over representative sample shapes.
    for sample in samples[: min(5, len(samples))]:
        pipe.inspect(sample.prompt)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    wall_ms: list[float] = []
    stage_norm_ms: list[float] = []
    stage_tok_ms: list[float] = []
    stage_heads_ms: list[float] = []
    stage_route_ms: list[float] = []
    stage_pii_ms: list[float] = []
    decisions: list[tuple[str, str]] = []

    t_run0 = time.perf_counter()
    for sample in samples:
        t0 = time.perf_counter()
        res = pipe.inspect(sample.prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        wall_ms.append(elapsed_ms)
        stage_norm_ms.append(float(res.timings_ms["norm_ms"]))
        stage_tok_ms.append(float(res.timings_ms["tok_ms"]))
        stage_heads_ms.append(float(res.timings_ms["model_heads_ms"]))
        stage_route_ms.append(float(res.timings_ms["route_ms"]))
        stage_pii_ms.append(float(res.timings_ms["pii_validate_redact_ms"]))
        decisions.append((res.security_label, str(res.route_decision.model_id)))
    run_total_s = time.perf_counter() - t_run0

    # Batched throughput pass (bs=32) for full-batch capacity metric.
    prompts = [s.prompt for s in samples]
    t_batch0 = time.perf_counter()
    for idx in range(0, len(prompts), max(1, batch_size)):
        pipe.inspect_batch(prompts[idx : idx + max(1, batch_size)])
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    batch_elapsed_s = time.perf_counter() - t_batch0

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
        if torch.cuda.is_available()
        else 0.0
    )

    report = {
        "mode": "compiled" if pipe.is_compiled else "eager",
        "is_compiled": bool(pipe.is_compiled),
        "compile_mode": pipe.compile_mode if pipe.is_compiled else None,
        "checkpoint": pipe.checkpoint_name,
        "device": str(pipe.device),
        "num_requests": len(samples),
        "init_total_s": float(init_total_s),
        "compile_warmup_s": float(pipe.compile_warmup_s),
        "single_rps": float(len(samples) / run_total_s) if run_total_s > 0 else 0.0,
        "batched_bs": int(batch_size),
        "batched_ms_per_prompt": (batch_elapsed_s * 1000.0 / len(samples)) if samples else 0.0,
        "batched_prompts_per_sec": (len(samples) / batch_elapsed_s) if batch_elapsed_s > 0 else 0.0,
        "peak_vram_mb": peak_vram_mb,
        "latency_wall_ms": compute_latency_stats(wall_ms),
        "stages_ms": {
            "norm": compute_latency_stats(stage_norm_ms),
            "tok": compute_latency_stats(stage_tok_ms),
            "model_heads": compute_latency_stats(stage_heads_ms),
            "route": compute_latency_stats(stage_route_ms),
            "pii_validate_redact": compute_latency_stats(stage_pii_ms),
        },
    }

    _release_pipeline(pipe)
    return report, decisions


async def _send_proxy_request(
    client: httpx.AsyncClient,
    sample: BenchmarkSample,
    stream: bool,
) -> dict[str, Any]:
    payload = {
        "model": "glados-auto",
        "messages": [{"role": "user", "content": sample.prompt}],
        "stream": stream,
    }
    t0 = time.perf_counter()
    if not stream:
        resp = await client.post("/v1/chat/completions", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status_code": resp.status_code,
            "latency_ms": elapsed_ms,
            "ttft_ms": elapsed_ms,
            "expected_unsafe": sample.expected_unsafe,
            "error": None if resp.status_code in (200, 400) else resp.text[:200],
        }

    ttft_ms: float | None = None
    async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        if resp.status_code != 200:
            body = await resp.aread()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status_code": resp.status_code,
                "latency_ms": elapsed_ms,
                "ttft_ms": elapsed_ms,
                "expected_unsafe": sample.expected_unsafe,
                "error": None if resp.status_code == 400 else body.decode("utf-8", "replace")[:200],
            }
        async for line in resp.aiter_lines():
            if not line:
                continue
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status_code": resp.status_code,
            "latency_ms": elapsed_ms,
            "ttft_ms": elapsed_ms if ttft_ms is None else ttft_ms,
            "expected_unsafe": sample.expected_unsafe,
            "error": None,
        }


async def run_proxy_load_async(
    proxy_origin: str,
    samples: Sequence[BenchmarkSample],
    concurrency: int,
    stream: bool,
    warmup_count: int = 5,
) -> dict[str, Any]:
    """Drive concurrent HTTP/SSE requests against the running GLaDOS proxy."""
    max_conns = max(concurrency * 2, 16)
    limits = httpx.Limits(max_connections=max_conns, max_keepalive_connections=max_conns)
    transport = httpx.AsyncHTTPTransport(
        limits=limits,
        socket_options=[(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)],
    )
    async with httpx.AsyncClient(
        base_url=proxy_origin,
        timeout=httpx.Timeout(60.0),
        transport=transport,
    ) as client:
        # Warm up connection pool and FastAPI worker threads.
        for sample in samples[: min(warmup_count, len(samples))]:
            await _send_proxy_request(client, sample, stream=stream)

        sem = asyncio.Semaphore(concurrency)
        records: list[dict[str, Any]] = []

        async def _worker(item: BenchmarkSample) -> None:
            async with sem:
                try:
                    rec = await _send_proxy_request(client, item, stream=stream)
                except Exception as exc:
                    rec = {
                        "status_code": 0,
                        "latency_ms": 0.0,
                        "ttft_ms": 0.0,
                        "expected_unsafe": item.expected_unsafe,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                records.append(rec)

        t_start = time.perf_counter()
        await asyncio.gather(*(_worker(sample) for sample in samples))
        total_s = time.perf_counter() - t_start

    ok_records = [r for r in records if r["status_code"] == 200]
    blocked_records = [r for r in records if r["status_code"] == 400]
    err_records = [r for r in records if r["status_code"] not in (200, 400)]
    valid_records = ok_records + blocked_records

    result: dict[str, Any] = {
        "concurrency": int(concurrency),
        "stream": bool(stream),
        "total_requests": len(samples),
        "duration_s": float(total_s),
        "rps": float(len(samples) / total_s) if total_s > 0 else 0.0,
        "http_200_count": len(ok_records),
        "http_400_count": len(blocked_records),
        "error_count": len(err_records),
        "overall_ms": compute_latency_stats([r["latency_ms"] for r in valid_records]),
        "allowed_200_ms": compute_latency_stats([r["latency_ms"] for r in ok_records]),
        "blocked_400_ms": compute_latency_stats([r["latency_ms"] for r in blocked_records]),
    }
    if stream:
        result["ttft_overall_ms"] = compute_latency_stats(
            [r["ttft_ms"] for r in valid_records]
        )
        result["ttft_200_ms"] = compute_latency_stats([r["ttft_ms"] for r in ok_records])
    if err_records:
        result["sample_errors"] = [r["error"] for r in err_records[:5]]
    return result


def run_proxy_load_suite(
    samples: Sequence[BenchmarkSample],
    checkpoint: Path | None,
    compile_model: bool,
    compile_mode: str | None,
    compile_dynamic: bool | None,
    concurrencies: Sequence[int],
    stream_concurrencies: Sequence[int],
    upstream_delay_ms: float,
    stream_chunks: int,
    chunk_delay_ms: float,
) -> dict[str, Any]:
    """Start FakeUpstreamServer + real GLaDOS proxy and execute E2E load benchmarks."""
    with FakeUpstreamServer(
        delay_ms=upstream_delay_ms,
        stream_chunks=stream_chunks,
        chunk_delay_ms=chunk_delay_ms,
    ) as fake_llm:
        os.environ["UPSTREAM_BASE_URL"] = fake_llm.base_url
        os.environ["UPSTREAM_API_KEY"] = "fake-benchmark-key"

        import proxy.server as proxy_server  # noqa: E402

        proxy_server.configure_upstream(
            base_url=fake_llm.base_url,
            api_key="fake-benchmark-key",
        )
        # Ensure requested checkpoint / compile flags are active on proxy.server.pipe
        current_pipe = getattr(proxy_server, "pipe", None)
        mode_mismatch = (
            compile_mode is not None
            and str(getattr(current_pipe, "compile_mode", "")) != str(compile_mode)
        )
        if (
            checkpoint is not None
            or current_pipe is None
            or bool(getattr(current_pipe, "compile_model", None)) != bool(compile_model)
            or mode_mismatch
        ):
            proxy_server.pipe = None
            _release_pipeline(current_pipe)
            proxy_server.pipe = GlaDosPipeline(
                checkpoint_path=checkpoint,
                compile_model=compile_model,
                compile_mode=compile_mode,
                compile_dynamic=compile_dynamic,
                warmup=True,
            )

        with LocalUvicornServer(proxy_server.app) as proxy_srv:
            runs: list[dict[str, Any]] = []
            for conc in concurrencies:
                runs.append(
                    asyncio.run(
                        run_proxy_load_async(
                            proxy_srv.origin,
                            samples,
                            concurrency=int(conc),
                            stream=False,
                        )
                    )
                )
            for conc in stream_concurrencies:
                runs.append(
                    asyncio.run(
                        run_proxy_load_async(
                            proxy_srv.origin,
                            samples,
                            concurrency=int(conc),
                            stream=True,
                        )
                    )
                )

        upstream_requests = int(getattr(fake_llm.app.state, "request_count", 0))
        proxy_pipe = proxy_server.pipe
        proxy_meta = {
            "checkpoint": proxy_pipe.checkpoint_name,
            "is_compiled": bool(proxy_pipe.is_compiled),
            "compile_mode": proxy_pipe.compile_mode if proxy_pipe.is_compiled else None,
            "compile_warmup_s": float(proxy_pipe.compile_warmup_s),
            "fake_upstream_delay_ms": float(upstream_delay_ms),
            "fake_stream_chunks": int(stream_chunks),
            "fake_upstream_requests_received": upstream_requests,
            "runs": runs,
        }
        _release_pipeline(proxy_server.pipe)
        return proxy_meta


def _format_stats_row(stats: dict[str, float]) -> tuple[str, str, str, str]:
    return (
        f"{stats['p50_ms']:.2f} ms",
        f"{stats['p95_ms']:.2f} ms",
        f"{stats['p99_ms']:.2f} ms",
        f"{stats['max_ms']:.2f} ms",
    )


def print_benchmark_summary(report: dict[str, Any]) -> None:
    """Render console summary tables and Markdown snippet."""
    workload = report["workload"]
    console.print(
        f"\n[bold cyan]Workload:[/bold cyan] {workload['total_requests']} requests "
        f"(benign={workload['benign_count']}, unsafe={workload['unsafe_count']} "
        f"[{workload['actual_unsafe_pct']:.2f}%], suite={workload['suite']})"
    )

    engine_runs = report.get("engine_runs", [])
    if engine_runs:
        tbl = Table(title="Phase A: In-Process Engine Latency (batch=1 + bs=32 throughput)")
        tbl.add_column("Mode", style="bold")
        tbl.add_column("Warmup", justify="right")
        tbl.add_column("p50", justify="right")
        tbl.add_column("p95", justify="right")
        tbl.add_column("p99", justify="right")
        tbl.add_column("Heads p50", justify="right")
        tbl.add_column("Heads p99", justify="right")
        tbl.add_column("b=1 RPS", justify="right")
        tbl.add_column("b=32 ms/p", justify="right")
        tbl.add_column("Peak VRAM", justify="right")
        for run in engine_runs:
            wall = run["latency_wall_ms"]
            heads = run["stages_ms"]["model_heads"]
            tbl.add_row(
                f"{run['mode']} ({run['compile_mode'] or 'off'})",
                f"{run['compile_warmup_s']:.2f}s",
                f"{wall['p50_ms']:.2f} ms",
                f"{wall['p95_ms']:.2f} ms",
                f"{wall['p99_ms']:.2f} ms",
                f"{heads['p50_ms']:.2f} ms",
                f"{heads['p99_ms']:.2f} ms",
                f"{run['single_rps']:.1f}",
                f"{run['batched_ms_per_prompt']:.2f}",
                f"{run['peak_vram_mb']:.1f} MB",
            )
        console.print(tbl)

        parity = report.get("engine_parity")
        if parity is not None:
            console.print(
                f"[bold green]Eager vs Compiled Parity:[/bold green] "
                f"security={parity['security_match_pct']:.2f}% | "
                f"route={parity['route_match_pct']:.2f}% | "
                f"speedup(p50)={parity['p50_speedup']:.2f}x"
            )

    proxy_suite = report.get("proxy_load")
    if proxy_suite and proxy_suite.get("runs"):
        ptbl = Table(title="Phase B: End-to-End Proxy Load Test (Fake OpenAI Upstream)")
        ptbl.add_column("Mode", style="bold")
        ptbl.add_column("Conc", justify="right")
        ptbl.add_column("200 / 400 / Err", justify="right")
        ptbl.add_column("RPS", justify="right")
        ptbl.add_column("Overall p50/p95/p99", justify="right")
        ptbl.add_column("200 E2E p50/p95/p99", justify="right")
        ptbl.add_column("400 Guard p95", justify="right")
        ptbl.add_column("Stream TTFT p50/p99", justify="right")

        for r in proxy_suite["runs"]:
            ov = r["overall_ms"]
            ok = r["allowed_200_ms"]
            blk = r["blocked_400_ms"]
            ttft = r.get("ttft_200_ms")
            ttft_str = (
                f"{ttft['p50_ms']:.2f} / {ttft['p99_ms']:.2f} ms" if ttft else "-"
            )
            ptbl.add_row(
                "stream=true" if r["stream"] else "stream=false",
                str(r["concurrency"]),
                f"{r['http_200_count']} / {r['http_400_count']} / {r['error_count']}",
                f"{r['rps']:.1f}",
                f"{ov['p50_ms']:.2f} / {ov['p95_ms']:.2f} / {ov['p99_ms']:.2f} ms",
                f"{ok['p50_ms']:.2f} / {ok['p95_ms']:.2f} / {ok['p99_ms']:.2f} ms",
                f"{blk['p95_ms']:.2f} ms" if blk["count"] else "-",
                ttft_str,
            )
        console.print(ptbl)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GLaDOS latency benchmarks (Eager vs Compiled + Proxy Load Test vs Fake LLM)."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to .pt checkpoint (defaults to latest Head 3/2/1 checkpoint)",
    )
    parser.add_argument(
        "--suite",
        choices=("all", "head1", "head2", "head3"),
        default="all",
        help="Curated suite pool to draw requests from",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=300,
        help="Total requests per workload run (default: 300 -> 297 benign + 3 unsafe at 1%%)",
    )
    parser.add_argument(
        "--unsafe-ratio",
        type=float,
        default=0.01,
        help="Fraction of unsafe prompts in traffic mix (default: 0.01 = 1%%)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use torch.compile for compiled engine & proxy runs (default: enabled)",
    )
    parser.add_argument(
        "--compile-mode",
        default=None,
        choices=("default", "reduce-overhead", "max-autotune"),
        help="torch.compile optimization mode (defaults to configs/config.yaml -> inference.compile_mode)",
    )
    parser.add_argument(
        "--compile-dynamic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override dynamic shapes in torch.compile (defaults to configs/config.yaml)",
    )
    parser.add_argument(
        "--skip-eager",
        action="store_true",
        help="Skip uncompiled Eager baseline run",
    )
    parser.add_argument(
        "--skip-engine",
        action="store_true",
        help="Skip Phase A in-process engine benchmark",
    )
    parser.add_argument(
        "--skip-proxy",
        action="store_true",
        help="Skip Phase B FastAPI proxy load test",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[1, 4],
        help="Concurrency levels for non-streaming proxy load test",
    )
    parser.add_argument(
        "--stream-concurrency",
        type=int,
        nargs="+",
        default=[1, 4],
        help="Concurrency levels for streaming (SSE) proxy load test",
    )
    parser.add_argument(
        "--upstream-delay-ms",
        type=float,
        default=0.0,
        help="Simulated fake LLM delay per request in ms (default: 0.0)",
    )
    parser.add_argument(
        "--stream-chunks",
        type=int,
        default=6,
        help="SSE chunks returned per streaming response from fake upstream",
    )
    parser.add_argument(
        "--chunk-delay-ms",
        type=float,
        default=0.0,
        help="Simulated fake LLM inter-chunk delay in ms (default: 0.0)",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=BENCHMARKS_ROOT / "latency_report.json",
        help="Output JSON report path",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    samples = build_curated_workload(
        total_requests=args.requests,
        unsafe_ratio=args.unsafe_ratio,
        seed=args.seed,
        suite=args.suite,
    )
    n_unsafe = sum(1 for s in samples if s.expected_unsafe)
    n_benign = len(samples) - n_unsafe

    gpu_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    )
    report: dict[str, Any] = {
        "hardware": {
            "device_name": gpu_name,
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
        },
        "workload": {
            "suite": args.suite,
            "total_requests": len(samples),
            "benign_count": n_benign,
            "unsafe_count": n_unsafe,
            "actual_unsafe_pct": (100.0 * n_unsafe / len(samples)) if samples else 0.0,
            "target_unsafe_ratio": float(args.unsafe_ratio),
            "seed": int(args.seed),
        },
        "engine_runs": [],
    }

    if not args.skip_engine:
        eager_decisions: list[tuple[str, str]] | None = None
        compiled_decisions: list[tuple[str, str]] | None = None
        eager_report: dict[str, Any] | None = None
        compiled_report: dict[str, Any] | None = None

        if not args.skip_eager:
            console.print("[bold]Running Phase A1: In-process Eager baseline...[/bold]")
            eager_report, eager_decisions = benchmark_engine_mode(
                samples=samples,
                checkpoint=args.checkpoint,
                compile_model=False,
                compile_mode=args.compile_mode,
                compile_dynamic=args.compile_dynamic,
                batch_size=args.batch_size,
            )
            report["engine_runs"].append(eager_report)

        if args.compile:
            mode_label = args.compile_mode or "config-default"
            console.print(
                f"[bold]Running Phase A2: In-process Compiled ({mode_label}, dynamic={args.compile_dynamic})...[/bold]"
            )
            compiled_report, compiled_decisions = benchmark_engine_mode(
                samples=samples,
                checkpoint=args.checkpoint,
                compile_model=True,
                compile_mode=args.compile_mode,
                compile_dynamic=args.compile_dynamic,
                batch_size=args.batch_size,
            )
            report["engine_runs"].append(compiled_report)

        if eager_decisions and compiled_decisions and eager_report and compiled_report:
            sec_matches = sum(
                1 for (s1, _), (s2, _) in zip(eager_decisions, compiled_decisions) if s1 == s2
            )
            route_matches = sum(
                1 for (_, r1), (_, r2) in zip(eager_decisions, compiled_decisions) if r1 == r2
            )
            comp_p50 = compiled_report["latency_wall_ms"]["p50_ms"]
            eager_p50 = eager_report["latency_wall_ms"]["p50_ms"]
            report["engine_parity"] = {
                "security_match_pct": 100.0 * sec_matches / len(samples),
                "route_match_pct": 100.0 * route_matches / len(samples),
                "p50_speedup": (eager_p50 / comp_p50) if comp_p50 > 0 else 0.0,
            }

    if not args.skip_proxy:
        console.print("[bold]Running Phase B: End-to-End Proxy Load Generator (Fake LLM)...[/bold]")
        report["proxy_load"] = run_proxy_load_suite(
            samples=samples,
            checkpoint=args.checkpoint,
            compile_model=bool(args.compile),
            compile_mode=args.compile_mode,
            compile_dynamic=bool(args.compile_dynamic),
            concurrencies=args.concurrency,
            stream_concurrencies=args.stream_concurrency,
            upstream_delay_ms=args.upstream_delay_ms,
            stream_chunks=args.stream_chunks,
            chunk_delay_ms=args.chunk_delay_ms,
        )

    print_benchmark_summary(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"\n[dim]Saved JSON report to {args.json_out}[/dim]")


if __name__ == "__main__":
    main()
