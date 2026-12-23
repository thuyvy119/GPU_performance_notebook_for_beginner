import pytest, torch
from triton_kernel import softmax
from pytorch_ref import softmax as softmax_ref
from pytorch_ref import naive_softmax 

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

@pytest.mark.parametrize("M,N", [
    (1, 1024),
    (4096, 1024),    # running example, BLOCK_SIZE = 1024, no padding
    (4096, 1000),    # BLOCK_SIZE = 1024, padding required
    (17, 512),
    (100, 2000),     # BLOCK_SIZE = 2048
])
def test_softmax_matches_torch(M, N):
    torch.manual_seed(0)
    x = torch.randn(M, N, device="cuda")
    torch.testing.assert_close(softmax(x), softmax_ref(x), rtol=1e-5, atol=1e-5)
    
def test_softmax_matches_naive():
    torch.manual_seed(0)
    x = torch.randn(512, 777, device="cuda")
    torch.testing.assert_close(softmax(x), naive_softmax(x), rtol=1e-5, atol=1e-5)
    
# a transposed view has stride(1) != 1, and kernel should refuse it rather than silently read wrong elements
def test_softmax_requires_contiguous_rows():
    x = torch.randn(300, 1024, device="cuda").t()  # transpose to make rows non-contiguous
    with pytest.raises(AssertionError):
        softmax(x)

def test_softmax_rows_sum_to_one():
    torch.manual_seed(0)
    x = torch.randn(64, 333, device="cuda")
    y = softmax(x)
    row_sums = y.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums), rtol=1e-5, atol=1e-5)

# without the 'subtract the max' step, exp() of a large input overflows to inf
# inf/inf = nan, so this test ensures that our kernel catches that bug and handles large inputs correctly
def test_softmax_large_values():
    x = torch.full((4, 12850.0), device="cuda")
    y = softmax(x)
    assert torch.isfinite(y).all()