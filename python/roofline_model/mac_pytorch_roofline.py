import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict

PEAK_FLOPS = 2.6e12  # FLOP/s, M1 GPU
PEAK_BW = 68e9  # bytes/s

# Choose "mps" for Apple Silicon GPU, or "cpu" for CPU + AMX/AVX
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
REPO_ROOT = Path(__file__).resolve().parents[2]


class RooflineResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    dtype: str
    device: str
    hardware: str
    gpu_cores: int | None
    torch_version: str
    git_commit: str
    run_at: str
    peak_bandwidth_gb_per_s: float
    ai: dict[int, float]
    gflops: dict[int, float]

    @property
    def peak_gflops(self) -> float:
        return max(self.gflops.values())

    @property
    def ridge_ai(self) -> float:
        return self.peak_gflops / self.peak_bandwidth_gb_per_s


def sync():
    if device.type == "mps":
        torch.mps.synchronize()


def _run(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT).stdout.strip()


def provenance() -> dict:
    chip = _run("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    mem = _run("sysctl", "-n", "hw.memsize")
    try:
        displays = json.loads(_run("system_profiler", "SPDisplaysDataType", "-json"))["SPDisplaysDataType"]
        gpu_cores = int(displays[0]["sppci_cores"])
    except (ValueError, KeyError, IndexError):
        gpu_cores = None
    dirty = _run("git", "status", "--porcelain", "--untracked-files=no")
    return {
        "device": device.type,
        "hardware": f"{chip}, {int(mem) // 2**30} GB" if mem.isdigit() else chip,
        "gpu_cores": gpu_cores,
        "torch_version": torch.__version__,
        "git_commit": _run("git", "rev-parse", "--short", "HEAD") + ("-dirty" if dirty else ""),
        "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def bytes_per_elem(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


def measure_peak_bandwidth(dtype: torch.dtype) -> float:
    vec_len = 32_000_000  # 100_000
    vA = torch.randn(vec_len, device=device, dtype=dtype)
    vB = torch.randn(vec_len, device=device, dtype=dtype)
    vC = torch.empty_like(vA)
    alpha = 2.5

    # Warmup
    for _ in range(5):
        torch.add(vA, vB, alpha=alpha, out=vC)
    sync()

    # Timed
    times = []
    for _ in range(25):
        start_time = time.perf_counter()
        torch.add(vA, vB, alpha=alpha, out=vC)
        sync()
        times.append(time.perf_counter() - start_time)

    # Memory accessed: bytes_per_elem*3*vec_len
    total_bytes = 3 * bytes_per_elem(dtype) * vec_len
    peak_bandwidth_gb_per_s = total_bytes / min(times) / 1.0e9  # use min time

    # Clear large memory allocation
    del vA, vB, vC
    if device.type == "mps":
        torch.mps.empty_cache()

    return peak_bandwidth_gb_per_s


def measure_gflops(dtype: torch.dtype) -> tuple[dict[int, float], dict[int, float]]:

    sizes = [128, 256, 512, 1024, 2048, 3072, 4096, 6144, 8192]
    result_runtime: dict[int, float] = {}
    measured_ai: dict[int, float] = {}
    measured_gflops: dict[int, float] = {}

    for N in sizes:
        A = torch.randn(N, N, device=device, dtype=dtype)
        B = torch.randn(N, N, device=device, dtype=dtype)

        # Warmup
        for _ in range(5):
            C = A @ B
        sync()

        # Benchmark
        runs = 20
        runtimes = []
        for _ in range(runs):
            sync()
            start = time.perf_counter()
            C = A @ B
            sync()
            runtimes.append(time.perf_counter() - start)

        result_runtime[N] = min(runtimes)

        # Roofline: FLOPs = 2*N^3, compulsory bytes read = 3 * b * N^2
        flops_computed = 2.0 * (N**3)
        bytes_accessed = 3.0 * bytes_per_elem(dtype) * (N**2)

        arithmetic_intensity = flops_computed / bytes_accessed
        gflops = (flops_computed / result_runtime[N]) / 1e9

        measured_ai[N] = arithmetic_intensity
        measured_gflops[N] = gflops

        del A, B, C
        if device.type == "mps":
            torch.mps.empty_cache()

    return (measured_ai, measured_gflops)


def measure_roofline(dtype: torch.dtype) -> RooflineResult:
    peak_bandwidth_gb_per_s = measure_peak_bandwidth(dtype)
    measured_ai, measured_gflops = measure_gflops(dtype)
    return RooflineResult(
        dtype=str(dtype).removeprefix("torch."),
        **provenance(),
        peak_bandwidth_gb_per_s=peak_bandwidth_gb_per_s,
        ai=measured_ai,
        gflops=measured_gflops,
    )


def plot_roofline(results: list[RooflineResult], path: str | None = "roofline.png") -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    max_ai = max(max(r.ai.values()) for r in results)
    max_gflops = max(r.peak_gflops for r in results)
    ai_axis = np.logspace(-1, np.log10(max_ai * 1.5), 500)

    plt.figure(figsize=(10, 6), dpi=150)
    for r, color in zip(results, colors, strict=False):
        bandwidth_roof = r.peak_bandwidth_gb_per_s * ai_axis
        compute_roof = np.full_like(ai_axis, r.peak_gflops)
        plt.loglog(
            ai_axis,
            np.minimum(bandwidth_roof, compute_roof),
            color=color,
            linewidth=2.5,
            label=(
                f"{r.dtype}: {r.peak_bandwidth_gb_per_s:.1f} GB/s, {r.peak_gflops:.0f} GFLOPs/s, "
                f"ridge {r.ridge_ai:.1f} FLOPs/B"
            ),
        )
        plt.loglog(ai_axis, bandwidth_roof, color=color, linestyle="--", alpha=0.35)
        plt.loglog(ai_axis, compute_roof, color=color, linestyle="--", alpha=0.35)
        plt.scatter([r.ridge_ai], [r.peak_gflops], color=color, zorder=5, s=60, marker="D")

        sizes = list(r.gflops)
        ai = [r.ai[N] for N in sizes]
        gflops = [r.gflops[N] for N in sizes]
        plt.scatter(ai, gflops, color=color, edgecolor="black", zorder=6, s=70)
        for N, x, y in zip(sizes, ai, gflops, strict=True):
            plt.annotate(f"{N}", (x, y), textcoords="offset points", xytext=(0, -8), ha="center", va="top", fontsize=6)

    plt.title(f"Empirical roofline, PyTorch GEMM (N x N) ({device.type.upper()})", fontsize=13, fontweight="bold")
    plt.xlabel("Arithmetic intensity (FLOPs / byte)", fontsize=11)
    plt.ylabel("Performance (GFLOPs / s)", fontsize=11)
    plt.ylim(bottom=1, top=max_gflops * 2.2)
    plt.xlim(left=0.1, right=max_ai * 1.5)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    if path:
        plt.savefig(path)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", nargs="+", default=["float32"], choices=["float32", "float16"])
    parser.add_argument("--out", type=Path, help="write results as JSON, e.g. benchmarks/results/roofline/m1.json")
    args = parser.parse_args()

    results = [measure_roofline(getattr(torch, name)) for name in args.dtype]

    for r in results:
        print(f"\n{r.dtype}")
        print(f"Measured bandwidth:                {r.peak_bandwidth_gb_per_s:.2f} GB/s")
        print(f"Measured compute ceiling (Max):    {r.peak_gflops:.2f} GFLOPs/s")
        print(f"Roofline ridge point:              {r.ridge_ai:.2f} FLOPs/Byte")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps([r.model_dump() for r in results], indent=2) + "\n")
        print(f"\nwrote {args.out}")

    plot_roofline(results)
