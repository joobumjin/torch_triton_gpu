import torch
import triton
import triton.language as tl

####
# In general, these kernels will be computing C = α*(A@B)+β*C for matrices A, B, C and scalars α, β
# where A is (M, K), B is (K, N), and C is (M, N)
####

# note that triton kernel instances are managed at a block level
# not a thread level


@triton.jit
def sgemm(a_ptr, b_ptr, c_ptr, M, N, K,
                sam, sak, sbk, sbn, scm, scn,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    """
    Each thread effectively calculates a dot product per entry

    s{a,b,c}{m,n,k}: strides along {m,n,k} for matrix {a,b,c}

    keep in mind that matrices are stored as float*'s
    """
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)

    offs_m = pid_x * BM + tl.arange(0, BM)
    offs_n = pid_y * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    # get the subsection of a that the block is responsible for
    # (BM, K)
    a_ptrs = a_ptr + offs_m[:, None] * sam + (offs_k)[None, :] * sak
    # get the subsection of b that the block is responsible for
    # (BN, K)
    b_ptrs = b_ptr + (offs_k)[:, None] * sbk + offs_n[None, :] * sbn

    dot = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_mask = offs_k + k < K

        a = tl.load(a_ptrs, mask=k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None], other=0.0)
        dot = tl.dot(a, b, dot)

        a_ptrs += BK * sak
        b_ptrs += BK * sbk

    # (BM, BN)
    c_ptrs = c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

    tl.store(c_ptrs, dot, mask=c_mask)
