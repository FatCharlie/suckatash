"""
Randomness helpers.

PROTOTYPE WARNING: NumPy's PCG64 is fast but NOT a cryptographic PRG.
A real implementation must expand the public matrix seed with AES-CTR
or SHAKE, and draw secrets/noise from a CSPRNG with a proper discrete
Gaussian sampler. Seeds here at least come from the OS entropy pool.
"""

import secrets
import numpy as np


def fresh_rng():
    return np.random.default_rng(secrets.randbits(128))


def uniform_u32(rng, shape):
    return rng.integers(0, 1 << 32, size=shape, dtype=np.uint64).astype(np.uint32)


def gaussian_i64(rng, shape, sigma):
    """Rounded continuous Gaussian (stand-in for a discrete Gaussian)."""
    return np.rint(rng.normal(0.0, sigma, size=shape)).astype(np.int64)


def public_matrix(seed, rows, cols):
    """Expand a short public seed into a uniform rows x cols matrix mod 2^32."""
    return uniform_u32(np.random.default_rng(seed), (rows, cols))
