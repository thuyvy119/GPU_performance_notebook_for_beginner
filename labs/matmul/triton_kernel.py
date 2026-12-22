"""Triton matrix multiplication: C = A @ B, with A: [M, K], B: [K, N], C: [M, N].

This is a teaching implementation: it tiles the output into BLOCK_M x BLOCK_N blocks
and loops over K in chunks of BLOCK_K, which is the minimum needed to use tl.dot and
to handle shapes that are not exact multiples of the block sizes. It intentionally
skips two things the official Triton matmul tutorial adds for speed:
  - L2-cache-friendly "grouped" program ordering
  - @triton.autotune over several block-size configurations
Both are left for later (Chapter 18, autotuning). See note.md for a fully worked,
small numeric example (M=N=K=20, BLOCK=16) tracing exactly what one program computes.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # Each program computes one BLOCK_M x BLOCK_N tile of the output C.
    # There are two grid dimensions here (unlike the 1D grids in vector_add,
    # relu, row_sum): one for which block of rows, one for which block of columns.

    pid_m = tl.program_id(axis=0)
    # Which block of output ROWS this program owns.
    pid_n = tl.program_id(axis=1)
    # Which block of output COLUMNS this program owns.

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # The BLOCK_M row indices of C (and of A) this program is responsible for.
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    # The BLOCK_N column indices of C (and of B) this program is responsible for.
    rk = tl.arange(0, BLOCK_K)
    # The BLOCK_K indices along the shared (reduction) dimension, for the FIRST
    # K-chunk. This gets shifted by BLOCK_K on every loop iteration below.

    # Addresses of the first BLOCK_M x BLOCK_K tile of A and BLOCK_K x BLOCK_N tile of B.
    # stride_am/stride_ak (and the b_/c_ versions) are "how many elements to skip
    # to move one step along that dimension" -- the same idea as row_sum's stride_m,
    # just one per dimension here since A, B, C are each 2D.
    a_ptrs = a_ptr + rm[:, None] * stride_am + rk[None, :] * stride_ak
    b_ptrs = b_ptr + rk[:, None] * stride_bk + rn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # The running partial sum for this program's output tile. We accumulate in
    # float32 regardless of the input dtype -- this is standard practice (and
    # what tl.dot does internally) because it is far less prone to rounding
    # error than accumulating in FP16/BF16 over many terms. See Chapter 11.

    # The K-loop: this is the reduction. Each iteration multiplies one
    # BLOCK_M x BLOCK_K slice of A by one BLOCK_K x BLOCK_N slice of B and adds
    # the result into acc -- the same "load -> combine -> accumulate" shape as
    # row_sum's reduction, just with a matrix product instead of tl.sum.
    for k in range(0, K, BLOCK_K):
        a_mask = (rm[:, None] < M) & (rk[None, :] + k < K)
        # Valid where the row is a real row of A AND the column is a real,
        # not-yet-exhausted column along K. (Needed whenever M or K isn't an
        # exact multiple of BLOCK_M / BLOCK_K -- see note.md section 3.)
        b_mask = (rk[:, None] + k < K) & (rn[None, :] < N)
        # Same idea for B: valid row along K, and a real column of B.

        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        # Masked-out entries become 0.0, which is the identity element for both
        # addition and multiplication-then-addition here: a padded row/column
        # contributes 0 to the dot product and does not corrupt the real sum
        # (the same identity-element idea as row_sum's masked tl.sum).

        acc = tl.dot(a, b, acc)
        # tl.dot computes the BLOCK_M x BLOCK_N matrix product of this a-tile and
        # b-tile, and adds it into acc in one step (this is what lets Triton use
        # the GPU's tensor cores -- see Chapter 11).

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
        # Slide both tiles one BLOCK_K step further along the shared dimension,
        # ready for the next loop iteration.

    c_ptrs = c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn
    c_mask = (rm[:, None] < M) & (rn[None, :] < N)
    # Only write where both the row and the column are real positions of C.
    tl.store(c_ptrs, acc, mask=c_mask)


def matmul(a: torch.Tensor, b: torch.Tensor,
          block_m: int = 64, block_n: int = 64, block_k: int = 32) -> torch.Tensor:
    assert a.is_cuda and b.is_cuda, "tensors must be on the GPU"
    assert a.ndim == 2 and b.ndim == 2, "expected 2D matrices"
    assert a.shape[1] == b.shape[0], f"shape mismatch: {a.shape} @ {b.shape}"

    M, K = a.shape
    K2, N = b.shape
    output = torch.empty((M, N), device=a.device, dtype=torch.float32)
    # We accumulate and store in float32 here for simplicity; a real kernel
    # would usually cast the output back to the input dtype (Chapter 11).

    grid = lambda meta: (
        triton.cdiv(M, meta["BLOCK_M"]),
        triton.cdiv(N, meta["BLOCK_N"]),
    )
    # A 2D grid: one program per (row-block, column-block) pair of the output.

    matmul_kernel[grid](
        a, b, output,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        output.stride(0), output.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return output


if __name__ == "__main__":
    torch.manual_seed(0)
    M, K, N = 1024, 1024, 1024
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)

    out_torch = (a.float() @ b.float())
    out_triton = matmul(a, b)

    programs = (triton.cdiv(M, 64), triton.cdiv(N, 64))
    print(f"shape: A{tuple(a.shape)} @ B{tuple(b.shape)}, grid: {programs} programs")
    print(f"max abs difference (torch vs triton): {(out_torch - out_triton).abs().max().item():.4f}")