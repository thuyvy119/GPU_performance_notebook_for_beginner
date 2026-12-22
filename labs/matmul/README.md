# Lab: Matrix Multiplication (PyTorch vs Triton)

Compute `C = A @ B` with PyTorch (cuBLAS) and with a tiled Triton kernel, check that they agree, and compare achieved TFLOP/s across shapes.

**Read next:** [`note.md`](note.md). It assumes you've read the vector_add and row_sum notes, and covers what's new here: a 2D grid, tiling the output, the K-loop reduction, and `tl.dot`. It includes a fully worked trace at `M=N=K=20, BLOCK=16`.

**Related chapters:** [Chapter 2](../../docs/part-1-foundations/02-arithmetic-intensity-roofline-amdahls-law.md) (hand-calculation, the ridge point, and the batching story), [Chapter 3](../../docs/part-1-foundations/03-compute-memory-bound-launch-overhead.md).

| File | Purpose |
| --- | --- |
| `note.md` | Deep-dive note: tiling, K-loop, `tl.dot`, worked trace, precision, batching story |
| `pytorch_ref.py` | Baseline: `a @ b` (cuBLAS) |
| `triton_kernel.py` | The tiled Triton kernel and its wrapper (no autotuning — see note.md §4) |
| `test_kernel.py` | Correctness tests: irregular shapes, FP16, identity matrix, shape-mismatch |
| `benchmark.py` | Square sweep (TFLOP/s) and skinny sweep (the LLM batching story) |

## Important: this is a teaching kernel, not a fast one

It is missing the L2-cache-friendly program ordering and the autotuning that make the official Triton matmul tutorial competitive with cuBLAS. Don't expect it to beat `a @ b`. See [`note.md`](note.md), section 4.

## Run it

From the repo root:

```bash
python -m pytest labs/matmul -v                              # correctness
python -m labs.matmul.triton_kernel                           # quick demo, M=K=N=1024, FP16
python -m labs.matmul.benchmark                                # square sweep, FP16
python -m labs.matmul.benchmark --sweep skinny --kn 4096        # batching story: vary M, fixed K=N
python -m labs.matmul.benchmark --dtype fp32 --peak-tflops 65   # mark your GPU's published peak
```

If Python cannot find `labs` or `benchmarks`, add an empty `__init__.py` to `labs/`, `labs/matmul/`, and `benchmarks/`.

## Results

Results are saved per GPU in `benchmarks/results/<gpu-name>/`:

- `matmul_fp16_square.csv` / `.png`
- `matmul_fp16_skinny.csv` / `.png`

After your first run, embed a plot here (replace `GPU-NAME`):

```markdown
![Matmul: PyTorch vs Triton](../../benchmarks/results/GPU-NAME/matmul_fp16_square.png)
```

## How the benchmark stays fair

- Both versions use the same inputs, dtype, and timing function (`benchmarks/benchmark_utils.py`).
- Correctness is checked before timing, with a tolerance that accounts for cuBLAS and the Triton kernel summing in different orders (see note.md §5).
- `triton.testing.do_bench` warms up, synchronizes the GPU, and clears the L2 cache between runs.