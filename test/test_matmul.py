import numpy as np
import torch
from ops.matmul import *

def test_matmul():
    M, N, K = 100, 80, 48
    a = np.random.randn(M, K).astype(np.float32)
    b = np.random.randn(K, N).astype(np.float32)
    c = np.zeros((M, N)).astype(np.float32)

    a_tensor = torch.from_numpy(a).to("mps")
    b_tensor = torch.from_numpy(b).to("mps")
    c_tensor = torch.from_numpy(c).to("mps")

    BM = BN = BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    sgemm[grid](a_tensor, b_tensor, c_tensor, 
                      M, N, K,
                      *a_tensor.stride(), *b_tensor.stride(), *c_tensor.stride(),
                      BM=BM, BN=BN, BK=BK)
    torch.mps.synchronize()

    ref = a.astype(np.float64) @ b.astype(np.float64) # CPU float64 reference
    err = float(np.abs(c_tensor.cpu().numpy() - ref).max())

    assert np.allclose(c_tensor.cpu().numpy(), ref, rtol=1e-4, atol=1e-5), f"Expected naive kernel to match cpu numpy comp for ({M},{K}) @ ({K},{N}), found max diff {err:.7f}"


if __name__ == "__main__":
    test_matmul()