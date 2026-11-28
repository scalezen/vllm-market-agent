import time

import torch

BYTES_TO_DTYPE: dict[int, torch.dtype] = {
    2: torch.float16,
    4: torch.float32,
    # 8: torch.float64, # MPS supports float32 as the largest size
}

PEAK_FLOPS = 2.6e12  # FLOP/s, M1 GPU
PEAK_BW = 68e9  # bytes/s

# Choose "mps" for Apple Silicon GPU, or "cpu" for CPU + AMX/AVX
float_bytes = 4  # 32-bit float
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
dtype = BYTES_TO_DTYPE[float_bytes]


def sync():
    if device.type == "mps":
        torch.mps.synchronize()


def measure_peak_bandwidth() -> float:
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

    # Memory accessed: float_bytes*3*vec_len
    total_bytes = 3 * float_bytes * vec_len
    peak_bandwidth_gb_per_s = total_bytes / min(times) / 1.0e9  # use min time

    # Clear large memory allocation
    del vA, vB, vC
    if device.type == "mps":
        torch.mps.empty_cache()

    return peak_bandwidth_gb_per_s


def measure_gflops() -> tuple[dict[int, float], dict[int, float]]:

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
        bytes_accessed = 3.0 * float_bytes * (N**2)

        arithmetic_intensity = flops_computed / bytes_accessed
        gflops = (flops_computed / result_runtime[N]) / 1e9

        measured_ai[N] = arithmetic_intensity
        measured_gflops[N] = gflops

        del A, B, C
        if device.type == "mps":
            torch.mps.empty_cache()

    return (measured_ai, measured_gflops)


def plot_roofline(
    peak_bandwidth_gb_per_s: float,
    measured_ai: dict[int, float],
    measured_gflops: dict[int, float],
    path: str = "roofline.png",
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    peak_compute_gflops = max(measured_gflops.values())
    ridge_point_ai = peak_compute_gflops / peak_bandwidth_gb_per_s

    ai_axis = np.logspace(-1, 3.2, 500)
    bandwidth_roof = peak_bandwidth_gb_per_s * ai_axis
    compute_roof = np.full_like(ai_axis, peak_compute_gflops)
    roofline = np.minimum(bandwidth_roof, compute_roof)

    plt.figure(figsize=(10, 6), dpi=150)
    plt.loglog(ai_axis, roofline, color="#1f77b4", linewidth=2.5, label="Empirical roofline")
    plt.loglog(ai_axis, bandwidth_roof, color="#1f77b4", linestyle="--", alpha=0.35)
    plt.loglog(ai_axis, compute_roof, color="#1f77b4", linestyle="--", alpha=0.35)
    plt.scatter(
        [ridge_point_ai],
        [peak_compute_gflops],
        color="#d62728",
        zorder=5,
        s=60,
        label=f"Ridge point ({ridge_point_ai:.1f} FLOPs/B)",
    )

    sizes = list(measured_gflops)
    ai = [measured_ai[N] for N in sizes]
    gflops = [measured_gflops[N] for N in sizes]
    plt.scatter(ai, gflops, color="#ff7f0e", edgecolor="black", zorder=6, s=70, label="PyTorch GEMM (N x N)")
    for N, x, y in zip(sizes, ai, gflops, strict=True):
        plt.annotate(f"{N}", (x, y), textcoords="offset points", xytext=(0, -8), ha="center", va="top", fontsize=6)

    plt.title(f"Empirical roofline ({device.type.upper()}, {dtype})", fontsize=13, fontweight="bold")
    plt.xlabel("Arithmetic intensity (FLOPs / byte)", fontsize=11)
    plt.ylabel("Performance (GFLOPs / s)", fontsize=11)
    plt.ylim(bottom=1, top=peak_compute_gflops * 2.2)
    plt.xlim(left=0.1, right=1500)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.text(
        0.25,
        peak_bandwidth_gb_per_s * 0.35,
        f"Bandwidth slope\n{peak_bandwidth_gb_per_s:.1f} GB/s",
        rotation=33,
        fontsize=9.5,
        color="#1f77b4",
        fontweight="bold",
    )
    plt.text(
        ridge_point_ai * 1.4,
        peak_compute_gflops * 1.12,
        f"Compute ceiling: {peak_compute_gflops:.1f} GFLOPs/s",
        fontsize=9.5,
        color="#1f77b4",
        fontweight="bold",
    )
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.show()


if __name__ == "__main__":

    peak_bandwidth_gb_per_s = measure_peak_bandwidth()
    measured_ai, measured_gflops = measure_gflops()

    peak_compute_gflops = max(measured_gflops.values())
    ridge_point_ai = peak_compute_gflops / peak_bandwidth_gb_per_s

    print(f"\nMeasured compute ceiling (Max):    {peak_compute_gflops:.2f} GFLOPs/s")
    print(f"Roofline ridge point:                 {ridge_point_ai:.2f} FLOPs/Byte")

    plot_roofline(peak_bandwidth_gb_per_s, measured_ai, measured_gflops)
