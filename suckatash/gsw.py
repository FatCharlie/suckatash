r"""
GSW-style encrypted boolean gates over plain LWE. Every operation is a matmul.

Gentry-Sahai-Waters (2013), secret-key flavour, unstructured lattice.

Notation (mod q = 2^32):

    n        : LWE dimension
    B = 2^b  : gadget base;  ell = 32 / b digits per number
    g        : (1, B, B^2, ..., B^(ell-1))           the gadget vector
    G        : I_(n+1) (x) g, shape (n+1) x N,  N = (n+1)*ell
    t        : (-s, 1), the secret as a length n+1 vector

    Encrypt bit mu:   C = [ A ; s^T A + e^T ] + mu * G      ((n+1) x N)
    Key identity:     t^T C = e^T + mu * t^T G             (noise + message)

Gadget decomposition G^{-1}(C) writes every entry of C in base B, so it
is an N x N matrix of small balanced digits in [-B/2, B/2) with G * G^{-1}(C) = C.

    Multiply (AND):   C1 (.) C2 = C1 * G^{-1}(C2)
    t^T (C1 (.) C2) = e1^T G^{-1}(C2)  +  mu1 * e2^T  +  mu1*mu2 * t^T G
                      \_______________/    \_______/
                        e1 grows by          e2 passes
                        ~ sqrt(N)*B          through unchanged

The asymmetry is the whole trick: keep the DEEP ciphertext on the RIGHT
and noise grows additively, so long chains need no bootstrapping.

    NOT a   = G - a
    a AND b = a (.) b
    a XOR b = a + b - 2 (a (.) b)

Decrypt: read t^T C at the column whose gadget entry is B^(ell-1) = 2^(32-b):
that entry is mu * 2^(32-b) + noise, correct while |noise| < 2^(31-b).
"""

import math
import numpy as np

from .modmat import modmatmul, modmatmul_small, as_u32, centered
from .rand import fresh_rng, uniform_u32, gaussian_i64


class GSW:
    def __init__(self, n=256, log_base=4, sigma=6.4):
        if 32 % log_base:
            raise ValueError("log_base must divide 32")
        self.n, self.b, self.sigma = n, log_base, sigma
        self.B = 1 << log_base
        self.ell = 32 // log_base
        self.N = (n + 1) * self.ell
        self.g = np.array([1 << (log_base * k) for k in range(self.ell)], dtype=np.uint32)
        self.top = 32 - log_base                       # log2 of the top gadget entry
        self.read_col = n * self.ell + self.ell - 1     # column of t^T G holding 2^top
        self.rng = fresh_rng()
        self._G = None

    # ---- keys and gadget ---------------------------------------------
    def keygen(self):
        return uniform_u32(self.rng, (self.n,))

    def _t(self, s):
        return np.concatenate([as_u32(-s.astype(np.int64)), np.ones(1, np.uint32)])

    @property
    def G(self):
        if self._G is None:
            G = np.zeros((self.n + 1, self.n + 1, self.ell), dtype=np.uint32)
            idx = np.arange(self.n + 1)
            G[idx, idx, :] = self.g
            self._G = G.reshape(self.n + 1, self.N)
        return self._G

    def decompose(self, C):
        """G^{-1}(C): BALANCED base-B digits in [-B/2, B/2), mean zero.

        Unsigned digits (0..B-1, mean B/2) would give every product's noise a
        shared offset sum(e)*B/2, which the next multiply then adds up N times.
        Balanced digits cancel that bias. A carry out of the top digit is
        multiplied by 2^32 = 0 (mod q), so it can be dropped.
        """
        v = C.astype(np.int64)
        half, mask = self.B // 2, self.B - 1
        D = np.empty((C.shape[0], self.ell, C.shape[1]), dtype=np.int8)
        for k in range(self.ell):
            d = v & mask
            v >>= self.b
            neg = d >= half
            d[neg] -= self.B
            v[neg] += 1
            D[:, k, :] = d
        return D.reshape(self.N, C.shape[1])

    # ---- encrypt / decrypt -------------------------------------------
    def encrypt(self, s, mu):
        A = uniform_u32(self.rng, (self.n, self.N))
        e = gaussian_i64(self.rng, (self.N,), self.sigma)
        b = as_u32(modmatmul(s[None, :], A)[0].astype(np.int64) + e)
        C = np.vstack([A, b[None, :]])
        if mu:
            C = as_u32(C.astype(np.int64) + int(mu) * self.G.astype(np.int64))
        return C

    def phase(self, s, C):
        return modmatmul(self._t(s)[None, :], C)[0]

    def decrypt(self, s, C):
        v = int(self.phase(s, C)[self.read_col])
        return ((v + (1 << (self.top - 1))) >> self.top) & (self.B - 1)

    def noise_bits(self, s, C):
        """(log2 max |noise|, log2 budget). Decodes mu first, then subtracts it."""
        mu = self.decrypt(s, C)
        tG = as_u32(self._t(s)[:, None].astype(np.int64) * self.g[None, :].astype(np.int64)).reshape(-1)
        err = centered(as_u32(self.phase(s, C).astype(np.int64) - mu * tG.astype(np.int64)))
        return math.log2(max(int(np.abs(err).max()), 1)), float(self.top - 1)

    # ---- gates --------------------------------------------------------
    def mul(self, C1, C2):
        """AND. Put the deeper (noisier) ciphertext as C2."""
        return modmatmul_small(C1, self.decompose(C2))

    def NOT(self, C):
        return as_u32(self.G.astype(np.int64) - C.astype(np.int64))

    def AND(self, a, b):
        return self.mul(a, b)

    def XOR(self, a, b):
        return self.xor_with(a, b, self.mul(a, b))

    def xor_with(self, a, b, ab):
        """a XOR b given an already computed a AND b (saves a multiply)."""
        return as_u32(a.astype(np.int64) + b.astype(np.int64) - 2 * ab.astype(np.int64))

    # ---- circuits -----------------------------------------------------
    def full_adder(self, a, b, c):
        """2 multiplies per bit. carry = ab + (a^b)c works as plain addition,
        because ab and (a^b) are never both 1."""
        ab = self.mul(a, b)
        x = self.xor_with(a, b, ab)
        xc = self.mul(x, c)                      # carry c is deep -> right side
        s = self.xor_with(x, c, xc)
        carry = as_u32(ab.astype(np.int64) + xc.astype(np.int64))
        return s, carry

    def add_bits(self, A_bits, B_bits, s):
        """Ripple-carry add of two little-endian encrypted bit lists."""
        carry = self.encrypt(s, 0)
        out = []
        for a, b in zip(A_bits, B_bits):
            bit, carry = self.full_adder(a, b, carry)
            out.append(bit)
        out.append(carry)
        return out
