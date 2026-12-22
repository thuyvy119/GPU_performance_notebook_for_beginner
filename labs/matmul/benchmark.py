"""Benchmark PyTorch vs Triton matmul and save a CSV and a plot.

Two sweeps are available:
    --sweep square (default)  M = N = K, grows together -> watch achieved TFLOP/s
                               approach (or fall short of) the GPU's peak as shapes grow.
    --sweep skinny             fixed K = N (e.g. 4096, a "weight matrix"), M grows from 1
                               upward -> the Chapter 2 story of why batching helps:
                               intensity grows roughly with M, moving the operation from
                               memory-limited (M=1, "decoding one token") toward
                               compute-limited (M=256+, "a batch of requests").

Run from the repo root:
    python -m labs.matmul.benchmark
    python -m labs.matmul.benchmark --sweep skinny --kn 4096
    python -m labs.matmul.benchmark --dtype fp16 --peak-tflops 312

Output (per GPU):
    benchmarks/results/<gpu>/matmul_<dtype>_<sweep>.csv
    benchmarks/results/<gpu>/matmul_<dtype>_<sweep>.png
"""
import argparse

import torch

from benchmarks.benchmark_utils import plot_two_panels, results_dir, save_csv, time_ms, tflops
from labs.matmul.pytorch_ref import matmul as torch_matmul
from labs.matmul.triton_kernel import matmul as triton_matmul

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--sweep", choices=["square", "skinny"], default="square")
    parser.add_argument("--min-pow", type=int, default=6, help="square sweep: smallest size is 2**min_pow")
    parser.add_argument("--max-pow", type=int, default=12, help="square sweep: largest size is 2**max_pow")
    parser.add_argument("--kn", type=int, default=4096, help="skinny sweep: fixed K = N")
    parser.add_argument("--m-max-pow", type=int, default=10, help="skinny sweep: largest M is 2**m_max_pow")
    parser.add_argument("--peak-tflops", type=float, default=None,
                        help="published peak TFLOP/s for this dtype (draws a dashed line)")
    args = parser.parse_args()

    dtype = DTYPES[args.dtype]
    providers = {"PyTorch": torch_matmul, "Triton": triton_matmul}
    rows = []

    if args.sweep == "square":
        shapes = [(2 ** p, 2 ** p, 2 ** p) for p in range(args.min_pow, args.max_pow + 1)]
        x_key, x_label = "M", "M = N = K"
    else:
        shapes = [(2 ** p, args.kn, args.kn) for p in range(0, args.m_max_pow + 1)]
        x_key, x_label = "M", f"M (rows of A), K = N = {args.kn}"

    for M, K, N in shapes:
        a = torch.randn(M, K, device="cuda", dtype=dtype)
        b = torch.randn(K, N, device="cuda", dtype=dtype)

        # 1) correctness first (Chapter 3, step 1) -- looser tolerance than the unit
        # tests since this compares against cuBLAS's own (different) summation order
        torch.testing.assert_close(triton_matmul(a, b), torch_matmul(a, b).float(),
                                   rtol=5e-2, atol=5e-2)

        # 2) estimate from Chapter 2: F = 2MNK, B_min = s(MK + KN + MN)
        s = a.element_size()
        flops = 2 * M * N * K
        logical_bytes = s * (M * K + K * N + M * N)
        intensity = flops / logical_bytes

        # 3) time both with the same method
        for name, fn in providers.items():
            median, p20, p80 = time_ms(lambda: fn(a, b))
            rows.append({
                "provider": name, "dtype": args.dtype, "M": M, "K": K, "N": N,
                "flops": flops, "logical_bytes": logical_bytes, "intensity": intensity,
                "time_ms": median, "time_p20_ms": p20, "time_p80_ms": p80,
                "tflops": tflops(flops, median),
            })
            print(f"{name:8s} M={M:<6d} K={K:<6d} N={N:<6d} {median:9.4f} ms  "
                 f"{rows[-1]['tflops']:8.2f} TFLOP/s  (intensity {intensity:.1f})")

        del a, b

    out = results_dir("matmul")
    stem = f"matmul_{args.dtype}_{args.sweep}"
    save_csv(rows, out / f"{stem}.csv")
    plot_two_panels(rows, list(providers), f"Matmul ({args.dtype}, sweep={args.sweep}): PyTorch vs Triton",
                    out / f"{stem}.png", args.peak_tflops,
                    x_key=x_key, x_label=x_label,
                    right_key="tflops", right_label="achieved TFLOP/s")
    print(f"saved {out / (stem + '.csv')} and {out / (stem + '.png')}")


if __name__ == "__main__":
    main()