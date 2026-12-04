"""
Matrix-native linear homomorphic encryption over plain (unstructured) LWE.

Use case: the client holds a private input vector x, the server holds a
plaintext matrix W (a model layer, a database). The server computes
W x on the *encrypted* x and never sees x or the result.

Notation (all arithmetic mod q = 2^32, i.e. free uint32 overflow):

    A  : m x n public matrix, expanded from a short seed (shared by everyone)
    s  : n-vector secret, FRESH for every encrypted vector
    e  : m-vector of small Gaussian noise, width sigma
    p  : plaintext modulus; messages live in Z_p
    D  : Delta = q / p, the scale that lifts the message above the noise

Encrypt   c = A s + e + D x                         (one matvec)
Server    y = W c = (W A) s + W e + D (W x)         (one matvec)
Hint      H = W A        (server computes once per W, offline; n columns)
Decrypt   y - H s = W e + D (W x)  -> round to the nearest multiple of D

Correct while every entry of the noise W e stays below D/2.
Batching: k vectors at once makes every step a real matmul:
    C = A S + E + D X,   S is n x k (one fresh secret column per vector).

This is the same structure as Regev (2005) encryption used the way
SimplePIR (Henzinger et al., 2022) uses it. Default n=1024, q=2^32,
sigma=6.4 follows SimplePIR's parameters, which they estimate at about
128-bit security. That estimate is theirs; nothing here re-derives it.
"""

import math
import numpy as np

from .modmat import modmatmul, as_u32, centered
from .rand import fresh_rng, uniform_u32, gaussian_i64, public_matrix


class LinearHE:
    def __init__(self, m, n=1024, p=256, sigma=6.4, seed=0):
        if (1 << 32) % p:
            raise ValueError("p must be a power of two")
        self.m, self.n, self.p, self.sigma = m, n, p, sigma
        self.delta = (1 << 32) // p
        self.A = public_matrix(seed, m, n)
        self.rng = fresh_rng()

    # ---- client -------------------------------------------------------
    def keygen(self, k=None):
        """One fresh secret per vector. k=None -> single vector."""
        shape = (self.n,) if k is None else (self.n, k)
        return uniform_u32(self.rng, shape)

    def encrypt(self, S, X):
        X = np.asarray(X)
        E = gaussian_i64(self.rng, X.shape, self.sigma)
        return as_u32(modmatmul(self.A, S).astype(np.int64) + E
                      + self.delta * X.astype(np.int64))

    def decrypt(self, S, H, Y):
        Z = as_u32(Y.astype(np.int64) - modmatmul(H, S).astype(np.int64))
        return ((Z.astype(np.uint64) + self.delta // 2) // self.delta % self.p).astype(np.int64)

    def noise_bits(self, S, H, Y, expected):
        """log2 of the largest |noise| entry, vs the budget log2(Delta/2)."""
        Z = as_u32(Y.astype(np.int64) - modmatmul(H, S).astype(np.int64)
                   - self.delta * (np.asarray(expected, dtype=np.int64) % self.p))
        worst = int(np.abs(centered(Z)).max())
        return math.log2(max(worst, 1)), math.log2(self.delta // 2)

    # ---- server -------------------------------------------------------
    def hint(self, W):
        """H = W A. Depends only on W and the public A, so it is offline work."""
        return modmatmul(W, self.A)

    def apply(self, W, C):
        return modmatmul(W, C)
