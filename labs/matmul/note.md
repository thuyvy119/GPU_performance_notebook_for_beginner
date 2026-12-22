# Note: Matrix Multiplication in Triton

> The deep-dive companion to [`README.md`](README.md) and [`triton_kernel.py`](triton_kernel.py).
> This note assumes we've read [`labs/vector_add/note.md`](../vector_add/note.md) (programs, masks) and [`labs/row_sum/note.md`](../row_sum/note.md) (reductions, strides, the identity-element idea). Matmul combines both ideas into a 2D grid with a K-loop.
>
> **Running example for the trace:** `M = N = K = 20`, `BLOCK_M = BLOCK_N = BLOCK_K = 16` (deliberately small and non-dividing, to make the masking visible — the wrapper's real defaults are `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32`, see section 5).
> **Related chapters:** [Chapter 2](../../docs/part-1-foundations/02-arithmetic-intensity-roofline-amdahls-law.md) (hand-calculation, section 2.3; the roofline and ridge point), [Chapter 3](../../docs/part-1-foundations/03-compute-memory-bound-launch-overhead.md).

## Contents

1. [The problem](#1-the-problem)
2. [What's new: a 2D grid and a K-loop](#2-whats-new-a-2d-grid-and-a-k-loop)
3. [A worked example at M = N = K = 20](#3-a-worked-example-at-m--n--k--20)
4. [Why this kernel is not expected to beat PyTorch](#4-why-this-kernel-is-not-expected-to-beat-pytorch)
5. [Precision: what dtype actually runs](#5-precision-what-dtype-actually-runs)
6. [Run it and read the results](#6-run-it-and-read-the-results)
7. [The batching story: why a "skinny" matmul is memory-bound](#7-the-batching-story-why-a-skinny-matmul-is-memory-bound)
8. [Experiments to try](#8-experiments-to-try)
9. [Open questions](#9-open-questions)

---

## 1. The problem

We have two matrices, `A: [M, K]` and `B: [K, N]`, on the GPU, and we want `C = A @ B`, shape `[M, N]`. PyTorch does this as `a @ b`, which calls into cuBLAS, NVIDIA's heavily tuned matrix-multiply library.

This is the first operation in the series that **can be compute-bound** (Chapter 2). Vector add, ReLU, and row sum all do very little arithmetic per byte moved; matmul can do a lot, because each element of `A` and `B` gets reused many times.

---

## 2. What's new: a 2D grid and a K-loop

### 2.1 Tiling: each program owns a block of the *output*

In every earlier lab, each program's job was obvious from the input: "this chunk of the array" or "this row." For matmul, we instead tile the **output** `C` into `BLOCK_M × BLOCK_N` rectangles, and one program computes one rectangle:

```python
pid_m = tl.program_id(axis=0)   # which block of output ROWS
pid_n = tl.program_id(axis=1)   # which block of output COLUMNS
```

This is our first **2D grid** — `tl.program_id` takes an `axis` argument (`0` or `1`) for exactly this reason. The grid itself becomes a tuple of two numbers: `(ceil(M / BLOCK_M), ceil(N / BLOCK_N))`.

### 2.2 The K-loop: a reduction, one tile at a time

To compute one `BLOCK_M × BLOCK_N` output tile, a program needs the **entire** row-strip of `A` (`BLOCK_M × K`) and the entire column-strip of `B` (`K × BLOCK_N`) — not just one `BLOCK_K`-sized piece. Loading all of `K` at once isn't practical when `K` is large, so we process it in `BLOCK_K`-sized chunks and **accumulate**:

```python
acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
for k in range(0, K, BLOCK_K):
    ...
    acc = tl.dot(a, b, acc)
    ...
```

This is the same reduction shape as row_sum's `load → combine → accumulate`, just repeated over multiple loop iterations instead of one `tl.sum` call, and with a matrix product (`tl.dot`) instead of a scalar sum.

### 2.3 `tl.dot`

```python
acc = tl.dot(a, b, acc)
```

`tl.dot(a, b, acc)` computes the matrix product of the `a` tile and `b` tile and adds it into `acc`, all as one call. This is the function that lets Triton target the GPU's **tensor cores** — specialized hardware for exactly this kind of small, dense matrix multiply (Chapter 11). Writing the equivalent with scalar multiplies and adds would not use this hardware path.

### 2.4 Two strides per matrix, not one

Row sum needed one stride (`stride_m`, to move between rows). A 2D matrix in general needs **two** strides, one per dimension — PyTorch tensors already track both (`x.stride(0)`, `x.stride(1)`), and the kernel takes all six (two each for `A`, `B`, `C`):

```python
a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
```

`rm[:, None]` and `rk[None, :]` are Triton's way of building a 2D grid of addresses from two 1D ranges (the same broadcasting idea NumPy and PyTorch use): `rm[:, None]` has shape `(BLOCK_M, 1)`, `rk[None, :]` has shape `(1, BLOCK_K)`, and adding them broadcasts to `(BLOCK_M, BLOCK_K)` — one address per entry of the tile.

---

## 3. A worked example at M = N = K = 20

With `BLOCK_M = BLOCK_N = BLOCK_K = 16`:

$$
\text{grid} = (\lceil 20/16 \rceil,\ \lceil 20/16 \rceil) = (2, 2)
$$

Four programs run: `(pid_m, pid_n) ∈ {0,1} × {0,1}`. We trace the **last** one, `(pid_m, pid_n) = (1, 1)` — the 2D equivalent of vector add's "trace the last program" — because it is the one whose tile sticks out past the edges of every matrix.

### 3.1 Row and column indices for this program

```
rm = 1*16 + [0..15] = [16, 17, ..., 31]
rn = 1*16 + [0..15] = [16, 17, ..., 31]
```

`rm < 20` is `True` for `rm ∈ {16, 17, 18, 19}` (4 values) and `False` for the rest (12 values) — the exact same "4 real, 12 phantom" shape for `rn`.

### 3.2 The K-loop has two iterations here

`range(0, 20, 16)` gives `k = 0` and `k = 16`.

| Iteration | `rk + k` | Valid K positions | What this means for `a_mask` / `b_mask` |
| --- | --- | --- | --- |
| `k = 0` | `[0..15]` | all 16 valid (`< 20`) | K-direction fully valid; only the row mask (for `a`) or column mask (for `b`) restricts anything |
| `k = 16` | `[16..31]` | only `{16,17,18,19}` valid (4 of 16) | **Both** directions are now partly masked |

So at `k = 0`, `a_mask` is a `16 × 16` tile that is `True` in its first 4 rows (real rows 16–19) and `False` in the rest — masked in one direction only, the same shape as vector add's tail mask. At `k = 16`, `a_mask` is `True` only in the **top-left 4 × 4 corner** of the 16 × 16 tile: 4 real rows **and** 4 real K-columns. The other 240 of 256 entries are masked out. The same is true for `b_mask`, and by the time we reach `tl.dot`, most of what's being multiplied is zeros.

### 3.3 Why the masked entries don't break the result

Masked loads use `other=0.0`. A padded row of `A` or padded column of `B` is all zeros, so its contribution to `acc = tl.dot(a, b, acc)` is exactly zero — it adds nothing and subtracts nothing. This is the identity-element idea from row_sum, one level up: `0` is the identity for addition, and a row/column of zeros is the "identity" contribution to a matrix product. We never need special-case code to "skip" the padded entries; the masking makes them harmless automatically.

### 3.4 The store

```python
c_mask = (rm[:, None] < M) & (rn[None, :] < N)
```

For `(pid_m, pid_n) = (1, 1)`, this is `True` only in the top-left `4 × 4` corner of the computed `16 × 16` tile — exactly `C[16:20, 16:20]`. The other 240 computed values are real numbers (not garbage — `tl.dot` still ran), but they correspond to rows/columns past 19, so they are never written.

---

## 4. Why this kernel is not expected to beat PyTorch

`a @ b` in PyTorch calls cuBLAS, which NVIDIA has tuned for years across every GPU generation: better tile sizes per shape and dtype, software pipelining (Chapter 19), and other optimizations this kernel does not attempt. Specifically, this kernel is missing two things the official Triton matmul tutorial adds:

- **L2-cache-friendly program ordering** ("grouped" launch order), which improves how much of `A` and `B` stay in cache across nearby programs.
- **Autotuning** (`@triton.autotune`) over several `(BLOCK_M, BLOCK_N, BLOCK_K)` configurations, picking whichever is fastest for the actual shape and GPU (Chapter 18).

So: don't be surprised, or worried, if this kernel is several times slower than `a @ b` at large sizes. The point of this lab is to understand tiling and the K-loop correctly, not to out-perform a library NVIDIA has spent years optimizing. Chapters 16 and 18 build toward a version that closes this gap.

---

## 5. Precision: what dtype actually runs

- The wrapper's default block sizes are `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` — these are a reasonable general-purpose choice, not a tuned one (see section 4).
- `acc` accumulates in **float32** regardless of the input dtype. This is standard practice: summing many FP16 or BF16 products directly can lose precision, while accumulating in FP32 and only casting back down at the end keeps the error much smaller (Chapter 11).
- The reference implementation's FP32 matmul may silently run as **TF32** on tensor cores depending on `torch.backends.cuda.matmul.allow_tf32` / `torch.set_float32_matmul_precision` (Chapter 2, section 2.3). If you compare FP32 timings against the Triton kernel and the numbers look suspiciously close (or suspiciously different) in TFLOP/s, check this setting — it changes both the achievable peak and the result's precision.
- `test_kernel.py` uses a looser tolerance for FP16 inputs than for FP32 ones, and `torch.testing.assert_close` for FP32 still needs a small tolerance (not exact equality) because the kernel's summation order (tiled, `BLOCK_K` at a time) differs from cuBLAS's internal order, and floating-point addition is not perfectly associative.

---

## 6. Run it and read the results

From the repo root:

```bash
python -m pytest labs/matmul -v                              # correctness
python -m labs.matmul.triton_kernel                           # quick demo, M=K=N=1024, FP16
python -m labs.matmul.benchmark                                # square sweep, FP16, TFLOP/s
python -m labs.matmul.benchmark --sweep skinny --kn 4096        # the batching story (section 7)
python -m labs.matmul.benchmark --dtype fp32 --peak-tflops 65   # FP32, with your GPU's peak marked
```

### 6.1 The tests

`test_kernel.py` checks shapes from `(1,1,1)` up to `(257,129,193)` — all irregular, non-multiples of the block sizes, so the K-loop and the boundary masks from section 3 actually get exercised — plus:

- **`test_matmul_fp16_inputs`**: FP16 in, FP32 accumulation, compared with a looser tolerance.
- **`test_matmul_identity`**: `A @ I = A`, which is exact enough to check tightly and doesn't depend on getting the summation order "close enough" to cuBLAS's.
- **`test_matmul_shape_mismatch_raises`**: incompatible shapes should fail loudly, not silently compute something wrong.

### 6.2 The square sweep

`benchmark.py --sweep square` grows `M = N = K` together and plots achieved **TFLOP/s** (not GB/s — matmul is the one operation here where FLOP/s is the informative metric; see Chapter 2). Look for:

- **Small sizes**: launch overhead and under-utilized tiles dominate; TFLOP/s will be far below peak.
- **Large sizes**: TFLOP/s should climb and then level off. Compare the level with your GPU's published peak for the dtype you used — and remember section 4's caveat about how far below cuBLAS this teaching kernel is likely to land.

### 6.3 My results

| GPU | Dtype | Peak TFLOP/s (published) | Largest-size TFLOP/s (PyTorch) | Largest-size TFLOP/s (Triton) |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |

---

## 7. The batching story: why a "skinny" matmul is memory-bound

Chapter 2 (section 2.3) works this out with real numbers: take `A: [M, 4096]` and `B: [4096, 4096]` (a "weight matrix") in BF16. `B` dominates the bytes moved no matter how small `M` is, so:

$$
\text{intensity} \approx \frac{2MNK}{s \cdot KN} = \frac{2M}{s}
$$

which grows roughly linearly with `M`. At `M = 1` (generating one token), intensity is about 1 — far below a typical GPU's ridge point — so the operation is memory-limited. At `M = 256` (a batch of 256 requests), intensity is around 228, which can be compute-limited.

`benchmark.py --sweep skinny --kn 4096` reproduces this directly: it fixes `K = N = 4096` and grows `M` from 1 upward, logging `intensity` in the CSV alongside the timing. Plot achieved TFLOP/s against `M` and compare the shape of the curve with Chapter 2's table. This is the measurement half of the roofline exercise in Chapter 2, section 2.11, now run on real hardware instead of estimated by hand.

---

## 8. Experiments to try

1. **Vary the block sizes.** Try `BLOCK_M, BLOCK_N, BLOCK_K` combinations like `(32,32,32)`, `(64,64,32)`, `(128,128,32)` at a fixed large square size. Which is fastest on your GPU? Is a bigger block always better?
2. **Remove the K-loop mask on an exact-multiple shape.** At `M=N=K=1024` (an exact multiple of the default blocks), does removing the `a_mask`/`b_mask` checks change correctness or speed? Why might it still matter even when every mask would evaluate to all-`True`?
3. **Compare FP16 vs FP32 achieved TFLOP/s** at the same square size. How much higher is the FP16 ceiling, and does that match the ratio of your GPU's published peaks for the two dtypes?
4. **Plot the skinny sweep's intensity against TFLOP/s** (instead of against `M`) and overlay it on the roofline figure from `benchmarks/plot_roofline.py` (Chapter 2) using `--point`. Does the curve bend near your GPU's ridge point the way Chapter 2 predicts?

---

## 9. Open questions

- What does the "grouped" program ordering from the official Triton tutorial actually change, and how much does it help on this GPU? (Chapter 18, autotuning; Chapter 16, GEMM and tiling)
- How does `tl.dot`'s performance depend on `BLOCK_K` relative to the tensor core's native tile size? (Chapter 11, tensor cores and precision)
- How much of the remaining gap to cuBLAS is tiling strategy versus lower-level instruction scheduling that only CUTLASS-level control can reach? (Chapter 25, CUTLASS)

---

## Where this leads

Matmul combines tiling (owning a block of the *output*, like no earlier lab), a K-loop reduction (the same shape as row_sum's reduction, repeated), and `tl.dot` (the first use of tensor cores in this series). It is also the first operation where "memory-bound vs. compute-bound" (Chapters 2 and 3) is not a foregone conclusion — section 7 shows the same kernel can be either, depending only on shape. Later labs build directly on this one: softmax reuses the row-reduction idea at a larger scale, layer norm reuses it twice (mean and variance), and kernel fusion (Chapter 17) asks when it's worth combining a matmul with the operation that follows it, the same way Chapter 3 asked about `add → activation → scale`.