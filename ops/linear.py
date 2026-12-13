import torch
import triton
import triton.language as tl


@triton.jit
def linear_forward(x_ptr, w_ptr, b_ptr, y_ptr, 
                   N, O, K,
                   sxn, sxk, swk, swo, syn, syo, sbo,
                   BN: tl.constexpr, BO: tl.constexpr, BK: tl.constexpr):
    """
    (N, K) @ (K, O) + (O,) => (N, O)

    s{x, w, b, out}{n, o, k}: strides along {n, o, k} for matrix {a,b,c}

    keep in mind that matrices are stored as float*'s
    """
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    offs_n = pid_x * BN + tl.arange(0, BN)
    offs_o = pid_y * BO + tl.arange(0, BO)
    offs_k = tl.arange(0, BK)

    x_ntile = x_ptr + offs_n[:, None] * sxn + offs_k[None, :] * sxk
    w_otile = w_ptr + offs_k[:, None] * swk + offs_o[None, :] * swo

    dot = tl.zeros((BN, BO), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = offs_k + k < K

        x_mask = (offs_n[:, None] < N) & k_mask[None, :]
        x = tl.load(x_ntile + k * sxk, mask=x_mask, other=0.0)

        w_mask = k_mask[:, None] & (offs_o[None, :] < O)
        w = tl.load(w_otile + k * swk, mask=w_mask, other=0.0)
        dot = tl.dot(x, w, dot)

    b_ptrs = b_ptr + offs_o * sbo
    b = tl.load(b_ptrs, mask=offs_o < O, other=0.0)
    dot += b[None, :]

    y_ptrs = y_ptr + offs_n[:, None] * syn + offs_o[None, :] * syo
    y_mask = (offs_n[:, None] < N) & (offs_o[None, :] < O)
    tl.store(y_ptrs, dot, mask=y_mask)

@triton.jit
def linear_igrads(x_ptr, w_ptr, b_ptr, xgrad_ptr,
                  N, O, K,
                  swk, swo, sxgk, sxgo,
                  BK: tl.constexpr, BO: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    #every thread block covers a block (BK, BO)
    offs_k = pid_x * BK + tl.arange(0, BK)
    offs_o = pid_y * BO + tl.arange(0, BO)

    k_mask = offs_k < K
    o_mask = offs_o < O

    #load slice w[bk, bo]
    w_ptrs = w_ptr + offs_k[:, None] * swk + offs_o[None, :] * swo
    w_vals = tl.load(w_ptrs, mask=k_mask[:, None] & o_mask[None, :], other=0.0)

    #store to xgrad
    xgrad_ptrs = xgrad_ptr + offs_k[:, None] * sxgk + offs_o[None, :] * sxgo
    tl.store(xgrad_ptrs, w_vals, mask=k_mask[:, None] & o_mask[None, :])

@triton.jit
def linear_wgrads(x_ptr, w_ptr, b_ptr, wgrad_ptr, bgrad_ptr,
                  N, O, K,
                  sxn, sxk, swgn, swgk, sbgn,
                  BN: tl.constexpr, BK: tl.constexpr):
    """
    w_grad has x repeated across the Out dim (each output feature gets to see all of x)
    b_grad is just a ones of shape (batch size, )
    """
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    #every thread block covers a block (BN, BK)
    offs_n = pid_x * BN + tl.arange(0, BN)
    offs_k = pid_y * BK + tl.arange(0, BK)
    
    n_mask = offs_n < N
    k_mask = offs_k < K

    # Load slice x[bn, bk]
    x_ptrs = x_ptr + offs_n[:, None] * sxn + offs_k[None, :] * sxk
    x_vals = tl.load(x_ptrs, mask=n_mask[:, None] & k_mask[None, :], other=0.0)

    # Store to wgrad[offs_n, offs_k]
    wgrad_ptrs = wgrad_ptr + offs_n[:, None] * swgn + offs_k[None, :] * swgk
    tl.store(wgrad_ptrs, x_vals, mask=n_mask[:, None] & k_mask[None, :])

    #store to bgrad
    #this is janky, but just as a proof of concept that it all can be done on GPU with triton
    if pid_y == 0: #if on the 0th block along K dim
        bgrad_ptrs = bgrad_ptr + offs_n[:, None] * sbgn + offs_k[None, :] * swgk
        bgrad_vals = tl.full((BN, BK), 1, dtype=bgrad_ptr.dtype.element_ty)
        bgrad_mask = n_mask[:, None] & (offs_k[None, :] == 0) #mask out all threads except for k=0
        tl.store(bgrad_ptrs, bgrad_vals, mask=bgrad_mask)