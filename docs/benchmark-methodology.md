# Benchmark Methodology

This document defines the minimum measurement practices for labs and
case studies in the GPU Performance Guidebook. It will evolve as the
project covers more advanced topics.

The objective is not to force every experiment into one benchmark tool.
It is to make results interpretable, comparable, and reproducible.

## 1. Define what is being measured

Before timing, state the measurement boundary.

-   **Kernel-only latency:** time spent executing a specific GPU kernel.
-   **Operation latency:** time for an operation that may launch one or
    more kernels, including the device work inside the measured
    boundary.
-   **End-to-end latency:** time for the complete workflow, potentially
    including Python, framework dispatch, allocations, transfers,
    synchronization, and other processing.

Do not compare results with different boundaries as though they measured
the same thing.

## 2. Record the environment

For each published result, record as much of the following as is
relevant:

-   GPU model and available memory.
-   GPU architecture / compute capability when known.
-   Operating system and driver version.
-   CUDA toolkit/runtime version.
-   Python, PyTorch, and Triton versions.
-   Relevant library versions, such as cuBLAS or benchmark utilities.
-   Input shapes, strides, dtypes, and numerical tolerances.
-   Kernel configuration, including tile sizes, `num_warps`, and
    `num_stages` where applicable.
-   Whether compilation, warmup, data allocation, transfers, and
    synchronization are included.
-   Benchmark tool and measurement method.
-   Whether other workloads were running on the GPU.

Hardware and software differences can change results. A benchmark result
should not be presented as universally representative without evidence.

## 3. Verify correctness first

A fast incorrect kernel is not an optimization.

Before measuring: 1. Compare the output with a trusted reference. 2.
Test representative shapes, including edge cases. 3. Check relevant
dtypes and layouts. 4. Use an explicit tolerance appropriate for the
operation and precision. 5. Include cases involving non-multiple tile
sizes or masked elements when relevant.

For floating-point operations, bitwise equality is often not the right
criterion because different execution orders and precision modes can
produce small numerical differences. Document the correctness criterion
used.

## 4. Warm up and separate compilation

JIT-compiled systems such as Triton may compile kernels on the first
invocation. First-use timing can also include initialization and cache
effects.

For steady-state execution benchmarks: - Invoke the operation before
collecting measurements. - Ensure compilation has completed. - Perform
warmup iterations. - Measure repeated executions separately from
compilation time.

If first-request or cold-start latency is the actual target, measure it
explicitly and label it as such. Do not silently mix cold-start and
steady-state measurements.

## 5. Account for asynchronous execution

CUDA operations are commonly asynchronous with respect to the host. A
host timer around a launch call may measure enqueue time rather than
completed GPU work.

Use an appropriate method: - **CUDA events** for timing work on the GPU
timeline, with correct event placement and synchronization when
collecting elapsed time. - **A GPU-aware benchmark utility** that
handles warmup, synchronization, and repeated execution correctly. -
**End-to-end wall-clock timing** when the target is the full application
or request; synchronize at the appropriate boundary so unfinished device
work is not omitted.

Do not insert synchronization arbitrarily into every production path:
synchronization can change concurrency and the behavior being measured.
The measurement method should match the question.

## 6. Repeat measurements

GPU timings vary due to clocks, temperature, background activity,
scheduling, cache state, and measurement overhead.

Recommended practice: - Run multiple repetitions. - Report a central
statistic such as median latency. - Report a distribution or percentiles
when useful, especially for end-to-end or request latency. - Investigate
outliers rather than automatically deleting them without explanation. -
Keep test conditions comparable between baseline and candidate.

For very short kernels, use a measurement approach that reduces timer
overhead and produces enough repeated work to make the result
meaningful.

## 7. Benchmark representative shapes

A single shape rarely characterizes a kernel.

Choose small, medium, and large cases that represent the intended
workload. Include awkward or boundary shapes where they matter, such as
dimensions that are not multiples of a tile size.

Record shapes and dtypes in the results. Different shapes can change the
bottleneck: - Tiny operations may be launch-bound. - Large elementwise
operations may be memory-bound. - Large GEMM may be compute-intensive. -
Resource usage and parallelism can alter performance for intermediate
shapes.

These are hypotheses to test, not guarantees.

## 8. Compare like with like

For a fair comparison: - Use identical input data, shapes, dtypes, and
correctness requirements. - Use the same timing boundary. - Apply
equivalent warmup and repetition policies. - State whether compilation
is included. - Ensure both implementations perform equivalent work. -
Confirm that outputs are consumed or otherwise measured in a way that
prevents invalid timing assumptions. - Note differences in library
algorithms, precision modes, or permitted approximations.

When comparing PyTorch with Triton, the PyTorch operation may itself
dispatch to optimized GPU libraries or specialized kernels. It is a
baseline, not necessarily a naïve implementation.

## 9. Report speedup carefully

Speedup is usually calculated as:

\[
`\text{Speedup}`{=tex}=`\frac{T_{\text{baseline}}}{T_{\text{candidate}}}`{=tex}
\]

For example, reducing latency from 100 microseconds to 50 microseconds
is a 2× speedup, or a 50% latency reduction.

Always report the baseline and candidate latency alongside speedup.
State the input shape, dtype, hardware, and timing method. Avoid
presenting a single favorable shape as proof that an optimization is
universally faster.

## 10. Estimate work and bandwidth responsibly

For matrix multiplication with dimensions (M `\times `{=tex}K) and (K
`\times `{=tex}N), a common operation-count estimate is:

\[ `\text{FLOPs}`{=tex} `\approx `{=tex}2MNK \]

For vector addition of two arrays with (N) elements of (s) bytes each,
the minimum logical traffic is approximately:

\[ `\text{Bytes}`{=tex} `\approx `{=tex}3Ns \]

Estimated effective throughput is calculated by dividing estimated work
or traffic by measured time.

These estimates describe logical work and data movement under stated
assumptions. They are not automatically equal to hardware-counter
measurements of executed instructions or physical DRAM traffic.

## 11. Profile after measuring

Use a benchmark to establish that a performance difference exists. Use
profiling to investigate why.

-   **Nsight Systems:** useful for CPU/GPU timelines, launch behavior,
    synchronization, and concurrency.
-   **Nsight Compute:** useful for kernel-level metrics, resource use,
    memory behavior, and performance analysis.

Profiling can add overhead and may change execution behavior. Do not
treat profiled timing as interchangeable with an unprofiled benchmark
unless the method is designed for that purpose.

## 12. Recommended result format

Every benchmark report should include:

  Field                           Record
  ------------------------------- -----------------------------------------
  Question / hypothesis           What are you testing?
  Operation and implementation    What code is measured?
  GPU and software environment    What system ran it?
  Input shape, dtype, layout      What workload was tested?
  Correctness criterion           How was output validated?
  Timing boundary and method      What does the time include?
  Warmup and repetitions          How was variability handled?
  Baseline latency                Measured value and units
  Candidate latency               Measured value and units
  Speedup                         Calculation from reported latencies
  Bottleneck interpretation       What evidence supports the explanation?
  Limitations / next experiment   What remains uncertain?

## 13. Checklist before publishing results

-   [ ] Correctness tested.
-   [ ] Hardware and software environment recorded.
-   [ ] Input shapes and dtypes recorded.
-   [ ] Compilation and warmup policy stated.
-   [ ] Asynchronous execution handled correctly.
-   [ ] Repeated measurements collected.
-   [ ] Baseline and candidate use comparable conditions.
-   [ ] Timing boundary clearly stated.
-   [ ] Speedup calculated from reported measurements.
-   [ ] Explanation distinguishes measured facts from hypotheses.

## References

-   [CUDA Programming
    Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html)
-   [Triton
    Tutorials](https://triton-lang.org/main/getting-started/tutorials/)
-   [Nsight Compute Profiling
    Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

This methodology is intentionally a baseline. Add more specific
protocols as the project introduces CUDA Graphs, concurrent workloads,
statistical comparisons, and end-to-end inference benchmarks.
