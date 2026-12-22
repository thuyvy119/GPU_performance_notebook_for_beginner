# Chapter 2: Arithmetic Intensity, Ridge Point, Roofline, and Amdahl's Law

> **Prerequisite:** [Chapter 1: Latency, throughput, FLOPs, bytes, bandwidth](01-latency-throughput-flops-bytes-bandwidth.md)


## Learning objectives

After this chapter, you should be able to:

- Explain arithmetic intensity in one sentence.
- Hand-calculate the work ($F$), the minimum bytes ($B$), and the arithmetic intensity for six common operations.
- Explain the ridge point and calculate it for a GPU.
- Read a roofline chart and use it to say how fast an operation can possibly go.
- Explain why estimates and measurements do not, by themselves, identify the real bottleneck.
- Use Amdahl's law to decide whether speeding up one kernel is worth the effort.

## 2.1 The question this chapter answers

In Chapter 1 you learned the vocabulary: latency, throughput, FLOPs, bytes, and bandwidth. Now a natural question appears:

> *My kernel takes 0.2 ms. Is that good? How fast could it possibly be? And is it worth my time to make it faster?*

This chapter gives you the tools to answer it:

- **Arithmetic intensity** and **hand calculations** let you describe an operation with a few numbers.
- The **roofline model** answers: *what is the best speed this operation can reach on this GPU?*
- **Amdahl's law** answers: *if I speed up this operation, how much faster does the whole program get?*

There are **two words we need to know** as they will appear in the following sections: *memory-limited* (the slowest part is moving data) and *compute-limited* (the slowest part is doing math). Chapter 3 explains these ideas in depth, and adds a third reason an operation can be slow (the fixed cost of starting work) that the roofline cannot show.

## 2.2 Arithmetic intensity

**Arithmetic intensity** is how much math you do for each byte of data you move:

$$
\text{arithmetic intensity} = \frac{\text{FLOPs}}{\text{bytes moved}} \quad (\text{FLOP per byte})
$$

Think of cooking. If a recipe needs you to carry one ingredient from a far-away fridge and then only stir it once, you spend your time walking. If a recipe needs you to carry the same ingredient once and then chop, boil, fry, and season it, you spend your time cooking. Arithmetic intensity is "how much cooking per trip to the fridge".

To get the intensity of an operation, you need only two numbers from Chapter 1:

1. **$F$**: the work (FLOPs, or operation counts where FLOPs are not meaningful).
2. **$B$**: the minimum logical bytes read and written.
3. Divide: $\text{intensity} = F / B$.

Three things to keep in mind:

- Intensity depends on the **shape** and the **dtype**, not only on the operation. FP16 moves half the bytes of FP32 for the same FLOPs, so the intensity doubles.
- It uses the **minimum logical bytes**. If an implementation reads the same data several times, the real intensity is lower than the number you calculate.
- It is a property of the *workload*. It says nothing yet about the hardware. We add the hardware in sections 2.4 and 2.5.

## 2.3 Hand-calculating six operations

Before comparing PyTorch and Triton implementations, we calculate $F$, $B$, and intensity by hand for six operations. These numbers become the baseline for every later chapter.

**Notation.**
- For vector operations, $N$ is the vector length.
- For row-wise operations (row sum, softmax, layer norm), $M$ is the number of rows and $N$ is the length of each row.
- For matrix multiplication only, $A$ is $M \times K$, $B$ is $K \times N$, and $C$ is $M \times N$. (Here the letter $B$ is a matrix, so we write the byte count as $B_{\min}$.)
- $s$ is the number of bytes per element (FP32: 4; FP16 and BF16: 2).

**Conventions.**
- A multiply-add counts as two FLOPs.
- "Minimum logical bytes" ($B_{\min}$) assumes each required input is read once and each output is written once.
- These estimates leave out temporary tensors that a particular implementation might create, and they do not promise what the GPU memory actually moves.

**Shapes used in the examples** (all FP32): vector operations $N = 10^6$; row operations $M = 1024$, $N = 256$; matrix multiplication $M = N = K = 1024$.

### Vector addition

For $c_i = a_i + b_i$:

- **Work:** one addition per element, so $F \approx N$.
- **Bytes:** read $a$, read $b$, write $c$, so $B_{\min} = 3Ns$.
- **Intensity:** $\dfrac{N}{3Ns} = \dfrac{1}{3s}$. For FP32 that is $1/12 \approx 0.083$ FLOP per byte.

Example: $N = 10^6$ gives $10^6$ additions, 12,000,000 bytes, and intensity 0.083.

### ReLU

For $y_i = \max(0, x_i)$:

- **Work:** there is no useful ordinary-FLOP count here. Implementations use compare, max, or select instructions, not arithmetic. Under the strict convention ReLU performs **0 FLOPs**. In this repo we report it as about **$N$ compare/select operations**, and we do not compare that number directly with FLOP counts from other operations.
- **Bytes:** read $x$, write $y$, so $B_{\min} = 2Ns$.
- **Intensity:** $\dfrac{N}{2Ns} = \dfrac{1}{2s}$. For FP32 that is 0.125 operations per byte (operations, not FLOPs).

Example: $N = 10^6$ gives about $10^6$ compare/select operations, 8,000,000 bytes, and intensity 0.125.

### Row-wise sum

For an $M \times N$ matrix reduced to one value per row, each row needs $N - 1$ additions:

- **Work:** $F \approx M(N - 1)$.
- **Bytes:** read the whole matrix and write one value per row, so $B_{\min} = MNs + Ms$.
- **Intensity:** about $\dfrac{MN}{MNs} = \dfrac{1}{s}$ when rows are long. For FP32 that is about 0.25.

Example: $M = 1024$, $N = 256$ gives $1024 \times 255 = 261{,}120$ additions, $1{,}048{,}576 + 4{,}096 = 1{,}052{,}672$ bytes, and intensity $0.248$.

### Softmax

For each row:

$$
m = \max_i x_i, \qquad e_i = \exp(x_i - m), \qquad y_i = \frac{e_i}{\sum_j e_j}
$$

- **Work, per row:**

| Step | Count |
| --- | --- |
| Max | $N - 1$ comparisons |
| Subtract $m$ | $N$ subtractions |
| Exponentials | $N$ `exp` calls |
| Sum | $N - 1$ additions |
| Normalize | $N$ divisions (or one reciprocal plus $N$ multiplications) |

  Adding these gives $5N - 2$ operations per row. A single count hides the fact that an `exp` or a division costs more than an addition, so **report exponentials and comparisons separately**.
- **Bytes:** read $x$, write $y$, so $B_{\min} = 2MNs$. This is a **lower bound**. It assumes no intermediate tensor is written and read back. A naive implementation that makes separate passes for max, exp-sum, and normalize can read the input several times and move more data. A fused implementation can approach the lower bound. Chapters 14 and 17 show how.
- **Intensity:** about $\dfrac{5MN}{2MNs} = \dfrac{5}{2s}$. For FP32 that is about 0.6 (counting each `exp` as one operation).

Example: $M = 1024$, $N = 256$ gives $1024 \times 1278 = 1{,}308{,}672$ operations (of which 262,144 are exponentials), 2,097,152 bytes, and intensity $0.624$.

### Matrix multiplication

For $C = AB$ with $A: [M, K]$, $B: [K, N]$, $C: [M, N]$:

- **Work:** each of the $MN$ outputs is a dot product of length $K$, so $F \approx 2MNK$.
- **Bytes:** read $A$ and $B$, write $C$, so $B_{\min} = s\,(MK + KN + MN)$.
- **Intensity:** $\dfrac{2MNK}{s(MK + KN + MN)}$.

Example: $M = N = K = 1024$, FP32 gives 2,147,483,648 FLOPs, 12,582,912 bytes, and intensity **170.7**. Real traffic depends on tiling, cache behavior, and reuse.

**Record the precision mode.** FP32 matrix multiplication may run on tensor cores as TF32 depending on settings (for example, `torch.set_float32_matmul_precision`). That changes both the numerical results and the achievable peak, so state it next to your measurement.

#### Same operation, different intensity

Matrix multiplication shows clearly why shape matters. Take the multiplication at the heart of LLM inference: $A$ is $M \times 4096$, $B$ is $4096 \times 4096$ (the weights), in BF16 ($s = 2$). The big weight matrix has to be read no matter how few rows $A$ has:

| Rows $M$ | FLOPs | Bytes | Intensity |
| --- | --- | --- | --- |
| 1 (one token) | 33.6 million | 33.6 MB | about 1 |
| 16 | 537 million | 33.8 MB | about 16 |
| 128 | 4.3 billion | 35.7 MB | about 120 |
| 256 | 8.6 billion | 37.7 MB | about 228 |

More rows reuse the same weights, so the intensity rises roughly in proportion to $M$. This is the main reason batching helps LLM serving.

### Layer normalization

For each row, layer normalization computes a mean and variance, normalizes, and may apply a learned scale $\gamma$ and bias $\beta$:

$$
\mu = \frac{1}{N}\sum_i x_i, \qquad
\sigma^2 = \frac{1}{N}\sum_i (x_i - \mu)^2, \qquad
y_i = \frac{x_i - \mu}{\sqrt{\sigma^2 + \epsilon}}\,\gamma_i + \beta_i
$$

- **Work, per row** (reusing the centered values $x_i - \mu$):

| Step | Approx. ops per row |
| --- | --- |
| Mean (sum and divide) | $N$ |
| Center: $x_i - \mu$ | $N$ |
| Square and sum for variance | $2N$ |
| Scale by reciprocal standard deviation | $N$ |
| **Subtotal (no affine)** | **$\approx 5N$** |
| Multiply by $\gamma$, add $\beta$ | $2N$ |
| **Total (with affine)** | **$\approx 7N$** |

  So the total is about $5MN$ to $7MN$ simple operations, plus one reciprocal square root per row. This is an **order-of-magnitude estimate, not a precise FLOP count**. The exact work depends on the variance algorithm (Chapter 15 covers Welford's method), the affine parameters, and fusion.
- **Bytes:** read $x$, write $y$, and read the two shared parameter vectors $\gamma$ and $\beta$: $B_{\min} = 2MNs + 2Ns$. This assumes each parameter vector is read once in the logical model; cache reuse and implementation details affect actual traffic. In training, the forward pass typically also writes the mean and reciprocal standard deviation ($2Ms$ extra bytes) for the backward pass.
- **Intensity:** about $\dfrac{5MN \text{ to } 7MN}{2MNs} = \dfrac{2.5 \text{ to } 3.5}{s}$. For FP32 that is about 0.6 to 0.9.

Example: $M = 1024$, $N = 256$ gives about $1.31 \times 10^6$ to $1.84 \times 10^6$ operations, 2,099,200 bytes, and intensity between 0.62 and 0.87.

### Summary table

All FP32. Vector operations $N = 10^6$; row operations $M = 1024$, $N = 256$; matmul $M = N = K = 1024$.

| Operation | Work $F$ | Min. logical bytes $B_{\min}$ | Arithmetic intensity |
| --- | --- | --- | --- |
| Vector add | $10^6$ FLOPs | 12,000,000 | 0.083 |
| ReLU | $10^6$ compare/select (0 FLOPs) | 8,000,000 | 0.125 (operations, not FLOPs) |
| Row sum | 261,120 FLOPs | 1,052,672 | 0.25 |
| Softmax | about $1.3 \times 10^6$ ops (262,144 `exp`) | 2,097,152 | about 0.6 |
| Layer norm | about $1.3$ to $1.8 \times 10^6$ ops | 2,099,200 | about 0.6 to 0.9 |
| Matmul | 2,147,483,648 FLOPs | 12,582,912 | about 171 |

Look at the last column. Five of these operations do less than one operation per byte moved, while the matmul does roughly 171. That gap, two to three orders of magnitude, is the premise of most of this course: it is why some kernels are limited by memory and others by arithmetic, and why fusion and tiling matter. To turn it into a statement about a real GPU, we need the hardware's side of the story.

## 2.4 What the GPU can do: two peak numbers

A GPU has two speed limits, and both are published in its specifications:

- **Peak compute**: the most math it can do per second, in FLOP/s (for example, 200 TFLOP/s).
- **Peak memory bandwidth**: the most data it can move per second, in bytes/s (for example, 2 TB/s).

Three practical tips:

1. **Pick the compute peak for the dtype you use.** FP32 CUDA-core throughput, TF32 tensor-core throughput, and BF16/FP16 tensor-core throughput can differ substantially. Also check whether the published figure assumes sparsity.
2. **Check whether a number is "dense" or "with sparsity".** Spec sheets sometimes list a higher figure that only applies to a special sparse mode. Use the dense number.
3. **Published peaks are rarely reached exactly.** Theoretical bandwidth is a hardware ceiling, not a performance promise. You can estimate sustainable bandwidth by benchmarking a large streaming operation, such as vector addition or memory copy. The result depends on the operation, access pattern, and memory level.

In this chapter we use an *illustrative* GPU with **200 TFLOP/s** and **2 TB/s**. It is not a specific product. Swap in your own GPU's numbers when you do the exercise.

## 2.5 The ridge point

The **ridge point** is the GPU's own arithmetic intensity: how much math it can do per byte it can move.

$$
\text{ridge point} = \frac{\text{peak compute}}{\text{peak memory bandwidth}}
$$

For our illustrative GPU:

$$
\frac{200 \times 10^{12}\ \text{FLOP/s}}{2 \times 10^{12}\ \text{B/s}} = 100\ \text{FLOP per byte}
$$

(Handy trick: TFLOP/s divided by TB/s gives FLOP/byte directly.)

The ridge point is a break-even line between two situations:

- Below the ridge point: The operation performs relatively little computation for each byte transferred. Data cannot arrive fast enough to keep the math units busy, so the operation is **memory-limited**.
- Above the ridge point: The operation performs relatively more computation per byte. The math units are the slowest part, so the operation is **compute-limited**.

Using the table in 2.3: vector add (0.083) is far below a ridge point of 100, and the 1024³ matmul (171) is above it.

**The ridge point changes.** A faster math path (such as tensor cores) raises the compute peak and therefore the ridge point: the GPU now needs *more* work per byte to stay busy, and more operations become memory-limited. In general, GPU math speed has grown faster than memory bandwidth over the years, so ridge points have tended to rise.

## 2.6 The roofline

The roofline puts the two limits together. For an operation with intensity $I$, the best speed it can reach is:

$$
\text{attainable FLOP/s} = \min\Big(\text{peak compute},\ I \times \text{peak bandwidth}\Big)
$$

This is just "whichever limit it hits first":
- The **slanted part** ($I \times \text{bandwidth}$): the speed is limited by how fast bytes arrive. More intensity means more math per byte, so you go faster.
- The **flat part** (peak compute): you have more than enough data, and the math units are the limit.

Draw this with intensity on the $x$ axis and speed on the $y$ axis (both log scales), and it looks like a roof. That is where the name comes from.

![Roofline for an illustrative GPU with 200 TFLOP/s and 2 TB/s](images/roofline-illustrative.png)

*Open circles mark each operation's **limit** (the highest point the roofline allows for its intensity). They are not measurements. The green cross is an example of a measured kernel sitting below its limit.*

### The same idea in time

You can also ask for the shortest possible time. An operation needs at least enough time to do all its math, and at least enough time to move all its bytes, so:

$$
\text{time} \ \ge\ \max\left(\frac{F}{\text{peak compute}},\ \frac{B_{\min}}{\text{peak bandwidth}}\right)
$$

Whichever of the two is bigger tells you what is limiting.

### Worked examples (illustrative GPU)

**Vector add, $N = 25$ million FP32 elements** (so $B_{\min} = 3 \times 25 \times 10^6 \times 4 = 300$ MB, using the formula from 2.3):

- Math time: $25 \times 10^6 / 200 \times 10^{12} = 0.000125$ ms
- Memory time: $300\ \text{MB} / 2\ \text{TB/s} = 0.15$ ms
- Memory time is far bigger, so the best possible time is about **0.15 ms**. Memory-limited.

As a speed: $0.083 \times 2\ \text{TB/s} \approx 0.167$ TFLOP/s, which is only 0.08% of the 200 TFLOP/s peak. That is not a problem. For a memory-limited operation, you judge success by **bandwidth** (how close to 2 TB/s), not by FLOP/s. If a 0.2 ms run was measured, it reached $0.15 / 0.2 = 75\%$ of the best possible.

**Matmul 1024³ (FP32 count, from 2.3):**

- Math time: $2.15 \times 10^9 / 200 \times 10^{12} \approx 10.7\ \mu\text{s}$
- Memory time: $12.6\ \text{MB} / 2\ \text{TB/s} \approx 6.3\ \mu\text{s}$
- Math time is bigger, so the best possible time is about **10.7 µs**. Compute-limited, *in principle*.

**Decode matmul ($M = 1$, $4096 \times 4096$, BF16, from the table in 2.3):**

- Math time: $33.6 \times 10^6 / 200 \times 10^{12} \approx 0.17\ \mu\text{s}$
- Memory time: $33.6\ \text{MB} / 2\ \text{TB/s} \approx 16.8\ \mu\text{s}$
- The best possible time is about **16.8 µs**, set entirely by reading the weights. This is the Chapter 1 hook in action: generating a token is limited by how fast the weights can be read.

**Same matmul with $M = 256$:** math time is about 42.9 µs and memory time about 18.9 µs, so it flips to compute-limited. Batching moved the operation across the ridge point.

## 2.7 How to read a roofline chart

To place a **measured** kernel on the chart:
- $x$ = its arithmetic intensity (from the hand calculation).
- $y$ = its achieved speed = $F$ ÷ measured time.

Then look at where it sits relative to the roof:

| What you see | What it suggests |
| --- | --- |
| **On or near the slanted roof** | You are close to the best possible speed for this memory-limited operation. To go faster you must move fewer bytes: fuse operations, use a smaller dtype, reuse data (Chapter 17 and later). |
| **On or near the flat roof** | You are close to the math limit. To go faster you need a faster math path (for example tensor cores) or a better algorithm. |
| **Far below the roof** | Something other than the two limits is slowing you down. Chapter 3 lists the usual suspects: launch overhead, too little parallelism, poor access patterns. |
| **Above the roof** | Your estimate is wrong (for example, the data was served from cache, or you counted bytes or FLOPs incorrectly). Re-check it. |

## 2.8 Why estimates do not identify the bottleneck

The numbers in this chapter are **estimates built from stated assumptions**, and measurements are **derived from those estimates plus timing**. Neither directly shows *why* a kernel is slow. The roofline is an **upper bound**, a ceiling and not a prediction. Be careful of these traps:
- **High effective bandwidth does not prove memory-bound.** If the logical bytes are served from cache, the estimate can even exceed the DRAM peak.
- **High FLOP/s does not prove compute-bound.** Different instruction types (tensor-core versus regular units) have very different peaks.
- **Low numbers do not identify a cause.** A kernel far below the roof may be limited by launch overhead, poor memory access patterns, low occupancy, synchronization, or something else entirely.
- **The estimate may not describe what actually ran.** Extra temporaries, multiple kernels, or a different algorithm change the real work and traffic.

And should be notice what the simple roofline does not include:
- It **ignores the fixed cost of launching work.** A tiny kernel can sit far below the roof even though nothing is wrong. (Chapter 3.)
- It assumes the GPU is **kept busy**, with enough independent work. (Chapters 5 and 8.)
- It uses **logical bytes**. Real traffic can be higher.
- The simple version uses **one** memory speed (GPU main memory). Real GPUs have caches and faster on-chip memory, and fancier "hierarchical" rooflines exist.
- The matmul above has a best time of 10.7 µs, but a matmul that small is unlikely to get near it. Being *allowed* to reach the roof does not mean you will.

The right procedure is: compare each measurement with the *relevant hardware limits* (published peaks for your exact GPU and precision), form a hypothesis, then look for **additional evidence**, such as profiler counters, to confirm or reject it. Chapter 3 will give the vocabulary for forming hypotheses, Chapter 22 (expected) and Lab provide the evidence.

> Do not conclude that a kernel is memory-bound solely because its effective bandwidth is high, or compute-bound solely because its FLOP/s is high. A point near the roof does not prove what the bottleneck is, and a point far from it does not tell you why.

## 2.9 See it, and play with it

A static picture is only the start. These are worth ten minutes each:
- **Interactive demo (BrrrViz):** [brrrviz.com/roofline/slow-kernels](https://brrrviz.com/roofline/slow-kernels). 
- **Interactive simulator (IIIT Hyderabad virtual lab):** [roofline analysis experiment](https://aca-iiith.vlabs.ac.in/exp/roofline-analysis/procedure.html). Move sliders for bandwidth and compute, and click to add your own points.
- **The scaling book, "All About Rooflines":** [jax-ml.github.io/scaling-book/roofline](https://jax-ml.github.io/scaling-book/roofline). Written for TPUs and LLMs, with clear diagrams of compute-bound versus memory-bound regions. The ideas transfer to GPUs.
- **Nsight Compute roofline charts:** the NVIDIA profiler can draw a roofline for a real kernel. See [Accelerating HPC applications with Nsight Compute roofline analysis](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis). We will use it in Chapter 22.
- **NERSC roofline guide:** [docs.nersc.gov/tools/performance/roofline](https://docs.nersc.gov/tools/performance/roofline/). More detail, including hierarchical rooflines.

## 2.10 Amdahl's law

The roofline looks at one kernel. But we usually care about a whole program or a whole request. This is where Amdahl's law helps.

**The idea in one sentence:** speeding up one part of a program can only help as much as the share of time that part takes.

Imagine a request that takes 100 ms, and one kernel takes 30 ms of it. Even if we made that kernel *infinitely* fast, we would still have 70 ms left. The best we can do is $100 / 70 \approx 1.43\times$ faster overall.

**The formula.** Let $p$ be the fraction of the original time spent in the part we improve, and $s$ be how many times faster we make that part:

$$
\text{overall speedup} = \frac{1}{(1 - p) + \dfrac{p}{s}}
$$

(Amdahl first described this for parallel processors. The same arithmetic works for speeding up any fraction of a program.)

**Example 1:** a kernel is 30% of the time ($p = 0.3$) and you make it 10× faster ($s = 10$):

$$
\frac{1}{0.70 + 0.03} = 1.37\times
$$

A tenfold improvement to the kernel gives under 1.4× overall.

**Example 2:** the kernel is 90% of the time and you make it 10× faster:

$$
\frac{1}{0.10 + 0.09} = 5.26\times
$$

**The ceiling.** Even with $s \to \infty$, the speedup is at most $1 / (1 - p)$:

| Share of time $p$ | Best possible overall speedup |
| --- | --- |
| 10% | 1.11× |
| 30% | 1.43× |
| 50% | 2× |
| 90% | 10× |
| 95% | 20× |

### Using the roofline and Amdahl together

1. **Profile the whole program** and find which parts take the most time (this is $p$ for each part).
2. **Pick the biggest part.**
3. **Use the roofline** on that kernel to see how much faster it could possibly get (this bounds $s$: current time ÷ best possible time).
4. **Plug $p$ and $s$ into Amdahl.** If the overall gain is small, look for a bigger target.

**Example.** A kernel takes 20% of the program, and its roofline says it could be at most 3× faster. Best case overall: $1 / (0.80 + 0.20/3) = 1.15\times$. That is a lot of work for a 15% gain. Perhaps there is a part that takes 60% of the time to look at first.

### Two cautions

- Amdahl assumes the *rest* of the program stays the same and the workload size is fixed. In practice, speeding up one part can reveal a new bottleneck somewhere else.
- It tells you the **maximum** gain, not the gain you will actually get.

## Check your understanding

Try to answer aloud before reading the model answer. These are also the kind of questions that come up in interviews.

**1. What is arithmetic intensity, and why does it matter?**
It is FLOPs divided by bytes moved. It tells you whether an operation asks for a lot of math per byte (it can keep the math units busy) or very little (it will wait for data). Compared with the GPU's ridge point, it gives a first guess at what limits the operation.

**2. Walk me through the work, bytes, and intensity of a vector add in FP32.**
One addition per element, so $F = N$. It reads two arrays and writes one, so $B = 3 \times 4 \times N = 12N$ bytes. Intensity is $1/12 \approx 0.083$ FLOP per byte.

**3. What is the ridge point, and how do you calculate it?**
It is peak compute divided by peak memory bandwidth, in FLOP per byte. Below it an operation is memory-limited; above it, compute-limited. It depends on the dtype, because different math paths have different peaks.

**4. A kernel sits far below the roofline. What does that tell you?**
That it is not limited only by memory bandwidth or peak compute. Something else is likely involved, such as launch overhead, too little parallelism, or poor memory access. I would check those next, with a size sweep and a profiler.

**5. Your kernel reaches a high effective bandwidth. Does that prove it is memory-bound?**
No. Effective bandwidth is computed from logical bytes, so cache hits can make it look higher than real DRAM traffic. I would compare it with the hardware peak and confirm with profiler counters.

**6. Why can a matmul be memory-bound?**
With few rows (for example one token in LLM decoding), the weight matrix has to be read in full but is used for very little math, so intensity is about 1. With many rows, the weights are reused and intensity rises.

**7. A kernel takes 30% of the runtime and you make it 10× faster. What happens to the whole program?**
$1 / (0.7 + 0.3/10) \approx 1.37\times$ faster. The most I could get from that kernel is $1/0.7 \approx 1.43\times$.

## Summary

- Arithmetic intensity is FLOPs per byte moved: calculate $F$, calculate $B_{\min}$, divide. It depends on the shape and dtype as well as the operation.
- Vector add, ReLU, row sum, softmax, and layer norm all sit below 1 operation per byte, while a large matmul is around 171. The same matmul can have intensity around 1 when it has very few rows.
- The ridge point is the GPU's own FLOP-per-byte ratio: peak compute divided by peak bandwidth. Below it an operation is memory-limited; above it, compute-limited.
- The roofline says the best speed is the smaller of peak compute and intensity × bandwidth. Equivalently, the minimum time is the larger of the math time and the memory time.
- The roofline is an upper bound. It ignores launch overhead and assumes the GPU is kept busy. Estimates and measurements generate hypotheses, not conclusions.
- Amdahl's law: overall speedup is $1 / ((1-p) + p/s)$. The gain from improving one part is capped by how much of the time that part takes.
- Use both: profile first, pick the biggest part, check its roofline, then estimate the overall gain.

## References

-  Williams, S., Waterman, A., Patterson, D. (2009). "Roofline: An Insightful Visual Performance Model for Multicore Architectures." *Communications of the ACM* 52(4), 65–76. The original roofline paper (title seen in other sources; check the DOI, doi:10.1145/1498765.1498785, before publishing).
- NVIDIA. [*GPU Performance Background User's Guide*](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html). Arithmetic intensity versus the ops:byte ratio.
- NVIDIA. [*Matrix Multiplication Background User's Guide*](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html). Matmul shapes that are math- or memory-limited; matrix-vector products are always memory-limited.
- Austin, J., et al. (2025). [*How to Scale Your Model*, "All About Rooflines"](https://jax-ml.github.io/scaling-book/roofline). Google DeepMind.
- Horace He. [*Making Deep Learning Go Brrrr From First Principles*](https://horace.io/brrr_intro.html) (2022). Compute, memory bandwidth, and overhead; why compute has outpaced bandwidth.
- NERSC. [*Roofline Performance Model*](https://docs.nersc.gov/tools/performance/roofline/).
- NVIDIA Developer Blog. [*Accelerating HPC Applications with Nsight Compute Roofline Analysis*](https://developer.nvidia.com/blog/accelerating-hpc-applications-with-nsight-compute-roofline-analysis).
- IIIT Hyderabad Virtual Labs. [*Roofline Performance Model Analysis*](https://aca-iiith.vlabs.ac.in/exp/roofline-analysis/procedure.html). Interactive simulator.
- BrrrViz. [*Roofline*](https://brrrviz.com/roofline/slow-kernels). Interactive; its content loads dynamically and could not be read automatically, so check it yourself.
- Amdahl, G. M. (1967). "Validity of the Single Processor Approach to Achieving Large Scale Computing Capabilities." *AFIPS Spring Joint Computer Conference*, 483–485. doi:10.1145/1465482.1465560.