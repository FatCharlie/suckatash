"""
Exact matrix multiplication mod 2^32, done on ordinary float64 BLAS.

Why: integer matmul in NumPy (and on most GPUs) does not use the fast
BLAS / tensor-core paths. Float matmul does. So we split each uint32
into two 16-bit limbs, multiply the limbs as float64, and recombine.

    x = x_hi * 2^16 + x_lo,   y = y_hi * 2^16 + y_lo

    x*y mod 2^32 = x_lo*y_lo + 2^16*(x_lo*y_hi + x_hi*y_lo)   (mod 2^32)

The x_hi*y_hi term is multiplied by 2^32, so it vanishes mod 2^32.
That leaves at most 3 float matmuls; if one side already fits in 16 bits
(gadget digits, small weights) it is only 1 or 2.

Exactness: each limb product is < 2^32 and we sum K of them, so every
partial sum is an integer < 2^32 * K. float64 represents integers exactly
up to 2^53, so K <= 2^20 keeps every intermediate exact.
"""

import numpy as np

MAX_INNER = 1 << 20
_M16 = np.uint32(0xFFFF)
_S16 = np.uint64(16)
_M32 = np.uint64(0xFFFFFFFF)


def as_u32(x):
    """Wrap any integer array (possibly negative) into uint32 mod 2^32."""
    x = np.asarray(x)
    if x.dtype == np.uint32:
        return x
    return (x.astype(np.int64) & 0xFFFFFFFF).astype(np.uint32)


def centered(x):
    """uint32 -> signed int64 in [-2^31, 2^31)."""
    return np.asarray(x, dtype=np.uint32).view(np.int32).astype(np.int64)


def modmatmul_small(X, Y):
    """Exact (X @ Y) mod 2^32 where X is uint32 and Y holds small SIGNED ints, |Y| < 2^15.

    Only X needs splitting: |x_limb * y| < 2^31, summed K <= 2^20 times < 2^51.
    Two float matmuls total. Used for balanced gadget digits and signed weights.
    """
    X = as_u32(X)
    K = X.shape[-1]
    if K > MAX_INNER:
        raise ValueError(f"inner dimension {K} > {MAX_INNER}")
    Yf = np.asarray(Y).astype(np.float64)
    lo = (X & _M16).astype(np.float64) @ Yf
    hi = (X >> 16).astype(np.float64) @ Yf
    acc = lo.astype(np.int64) + (hi.astype(np.int64) << 16)   # int64 wraps harmlessly
    return (acc & 0xFFFFFFFF).astype(np.uint32)


def modmatmul(X, Y):
    """Exact (X @ Y) mod 2^32. X, Y: uint32 arrays (1-D or 2-D)."""
    X = as_u32(X)
    Y = as_u32(Y)
    K = X.shape[-1]
    if K > MAX_INNER:
        raise ValueError(f"inner dimension {K} > {MAX_INNER}: float64 would lose exactness")

    x_lo = (X & _M16).astype(np.float64)
    y_lo = (Y & _M16).astype(np.float64)
    x_hi_u = X >> 16
    y_hi_u = Y >> 16

    acc = (x_lo @ y_lo).astype(np.uint64)
    mid = None
    if y_hi_u.any():
        mid = (x_lo @ y_hi_u.astype(np.float64)).astype(np.uint64)
    if x_hi_u.any():
        t = (x_hi_u.astype(np.float64) @ y_lo).astype(np.uint64)
        mid = t if mid is None else mid + t
    if mid is not None:
        acc = acc + (mid << _S16)          # uint64 wraps; we only keep low 32 bits
    return (acc & _M32).astype(np.uint32)
