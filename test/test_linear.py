import numpy as np
import torch
from torch import nn
import triton

try:
    from .util import setup_module_path
except ImportError:
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from test.util import setup_module_path
setup_module_path()

from ops import linear

tols = {
    "rtol": 1e-4,
    "atol": 1e-5
}

def test_linear_fwd():
    N, O, K = 100, 80, 48
    x = np.random.randn(N, K).astype(np.float32)
    w = np.random.randn(K, O).astype(np.float32)
    b = np.random.randn(O).astype(np.float32)
    y = np.zeros((N, O)).astype(np.float32)

    x_tensor = torch.from_numpy(x).to("mps")
    w_tensor = torch.from_numpy(w).to("mps")
    b_tensor = torch.from_numpy(b).to("mps")
    y_tensor = torch.from_numpy(y).to("mps")

    BN = BO = BK = 32
    grid = (triton.cdiv(N, BN), triton.cdiv(O, BO))
    linear.linear_forward[grid](x_tensor, w_tensor, b_tensor, y_tensor, 
                           N, O, K,
                           *x_tensor.stride(), *w_tensor.stride(), *y_tensor.stride(), *b_tensor.stride(),
                           BN=BN, BO=BO, BK=BK)
    torch.mps.synchronize()

    layer = nn.Linear(K, O)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(w.T))
        layer.bias.copy_(torch.from_numpy(b))

    ref = layer(torch.from_numpy(x)) # CPU float64 reference
    err = float(np.abs(y_tensor.cpu().numpy() - ref.cpu().numpy()).max())

    assert np.allclose(y_tensor.cpu().numpy(), ref, **tols), f"Expected naive kernel to match cpu numpy comp for ({N},{K}) @ ({K},{O}), found max diff {err:.7f}"


def test_linear_iwbwd():
    N, O, K = 100, 80, 48
    x = np.random.randn(N, K).astype(np.float32)
    w = np.random.randn(K, O).astype(np.float32)
    b = np.random.randn(O).astype(np.float32)

    x_tensor = torch.from_numpy(x).to("mps")
    w_tensor = torch.from_numpy(w).to("mps")
    b_tensor = torch.from_numpy(b).to("mps")

    BN = BO = BK = 32

    #get xgrad with linear.linear_igrads
    x_grads = torch.empty((K, O), device="mps")
    grid = (triton.cdiv(K, BK), triton.cdiv(O, BO))
    linear.linear_igrads[grid](
        x_tensor, w_tensor, b_tensor, x_grads,
        N, O, K,
        *w_tensor.stride(), *x_grads.stride(),
        BK, BO
    )
    torch.mps.synchronize()

    #get wgrad, bgrad with linear.linear_wgrads
    w_grads = torch.empty((N, K), device="mps")
    b_grads = torch.empty((N, ), device="mps")

    grid = (triton.cdiv(N, BN), triton.cdiv(K, BK))
    linear.linear_wgrads[grid](
        x_tensor, w_tensor, b_tensor, w_grads, b_grads,
        N, O, K,
        *x_tensor.stride(), *w_grads.stride(), *b_grads.stride(),
        BN, BK
    )
    torch.mps.synchronize()

    layer = nn.Linear(K, O)
    with torch.no_grad():
        layer.weight.copy_(torch.from_numpy(w.T))
        layer.bias.copy_(torch.from_numpy(b))

    x_in = torch.from_numpy(x)
    x_in.requires_grad = True
    x_in.retain_grad()

    y = layer(x_in) 
    y.retain_grad()

    y_bar = torch.mean(y)
    y_bar.backward()

    xgrad_ref = x_in.grad
    wgrad_ref = layer.weight.grad
    bgrad_ref = layer.bias.grad

    #compose wgrad with y.grad
    upstream = y.grad
    upstream = upstream.to("mps")

    #funky transposing due to doing x@w instead of x@w.t
    x_comp = (upstream @ x_grads.T)
    w_comp = (upstream.T @ w_grads).T
    b_comp = (upstream.T @ b_grads)

    xgrad_ref = xgrad_ref.cpu()
    x_comp = x_comp.cpu()
    wgrad_ref = wgrad_ref.cpu()
    w_comp = w_comp.cpu()
    bgrad_ref = bgrad_ref.cpu()
    b_comp = b_comp.cpu()

    #check
    assert x_comp.shape == xgrad_ref.shape, f"Expected composed x_grad shape {xgrad_ref.shape}, got {x_comp.shape}"
    assert torch.allclose(w_tensor.cpu(), x_grads.cpu(), **tols), f"Expected input gradient to match Torch, found max diff {float(torch.abs(torch.from_numpy(w) - x_grads.cpu()).max())}"
    err = float(torch.abs(x_comp - xgrad_ref).max())
    assert torch.allclose(x_comp, xgrad_ref, **tols), f"Expected input gradient to match Torch, found max diff {err:.7f}"

    assert w_comp.shape == wgrad_ref.T.shape, f"Expected composed w_grad shape {wgrad_ref.T.shape}, got {w_comp.shape}"
    err = float(torch.abs(w_comp - wgrad_ref.T).max())
    assert torch.allclose(w_comp, wgrad_ref.T, **tols), f"Expected weight gradient to match Torch, found max diff {err:.7f}"

    assert b_comp.shape == bgrad_ref.shape, f"Expected composed b_grad shape {bgrad_ref.shape}, got {b_comp.shape}"
    err = float(torch.abs(b_comp - bgrad_ref).max())
    assert torch.allclose(b_comp, bgrad_ref, **tols), f"Expected bias gradient to match Torch, found max diff {err:.7f}"

if __name__ == "__main__":
    # test_linear_fwd()
    test_linear_iwbwd()