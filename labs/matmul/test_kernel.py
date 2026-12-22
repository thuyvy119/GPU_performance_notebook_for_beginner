"""Correctness tests: the Triton kernel must match PyTorch across shapes, including
ones that are not exact multiples of the kernel's block sizes (so the K-loop and
boundary masks are actually exercised, not just the common "everything divides evenly" case).

Run from the repo root (so `labs` and `benchmarks` can be imported):
    python -m pytest labs/matmul -v
"""
import pytest
import torch

from labs.matmul.pytorch_ref import matmul as torch_matmul
from labs.matmul.triton_kernel import matmul as triton_matmul

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# (M, K, N) triples:
#   (1, 1, 1)        -> smallest possible case, far smaller than any block size
#   (10, 10, 10)      -> smaller than the default blocks (64, 64, 32); almost entirely masked
#   (64, 32, 64)      -> exactly one tile in each dimension (default block sizes); mask all True
#   (100, 77, 53)     -> irregular, rectangular, not a multiple of any block size
#   (257, 129, 193)   -> bigger and still irregular, exercises several K-loop iterations
@pytest.mark.parametrize("M,K,N", [(1, 1, 1), (10, 10, 10), (64, 32, 64), (100, 77, 53), (257, 129, 193)])
def test_matmul_matches_torch_fp32(M, K, N):
    torch.manual_seed(0)
    a = torch.randn(M, K, device="cuda", dtype=torch.float32)
    b = torch.randn(K, N, device="cuda", dtype=torch.float32)
    out_torch = torch_matmul(a, b)
    out_triton = triton_matmul(a, b)
    # Different summation order (tiled vs. cuBLAS's own algorithm) gives slightly
    # different rounding, so we allow a small tolerance rather than exact equality.
    torch.testing.assert_close(out_triton, out_torch, rtol=1e-3, atol=1e-3)


def test_matmul_fp16_inputs():
    # FP16 inputs, FP32 accumulation (what the kernel does internally via tl.dot).
    # Tolerance is looser here because FP16 itself has limited precision.
    torch.manual_seed(0)
    M, K, N = 256, 256, 256
    a = torch.randn(M, K, device="cuda", dtype=torch.float16)
    b = torch.randn(K, N, device="cuda", dtype=torch.float16)
    out_torch = (a.float() @ b.float())
    out_triton = triton_matmul(a, b)
    torch.testing.assert_close(out_triton, out_torch, rtol=1e-2, atol=1e-1)


def test_matmul_identity():
    # A @ I == A, a hand-checkable case independent of floating-point summation order.
    M, K = 50, 50
    a = torch.randn(M, K, device="cuda", dtype=torch.float32)
    identity = torch.eye(K, device="cuda", dtype=torch.float32)
    out = triton_matmul(a, identity)
    torch.testing.assert_close(out, a, rtol=1e-4, atol=1e-4)


def test_matmul_shape_mismatch_raises():
    a = torch.randn(10, 20, device="cuda")
    b = torch.randn(21, 10, device="cuda")  # 21 != 20: incompatible
    with pytest.raises(AssertionError):
        triton_matmul(a, b)