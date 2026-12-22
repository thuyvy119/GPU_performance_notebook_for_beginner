import torch

def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a @ b

if __name__ == "__main__":
    torch.manual_seed(0)
    a = torch.rand(100, 200, device="cuda")
    b = torch.rand(200, 300, device="cuda")
    print("matmul(a, b) pytorch reference:", matmul(a, b)[:5, :5])