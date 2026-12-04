"""
Benchmark suckatash against plaintext. CPU only, NumPy + float64 BLAS.

    python bench.py           # add --gsw-secure to also time one gate at n=1024 (needs ~2 GB RAM)
"""

import sys
import time

import numpy as np
from suckatash import LinearHE, GSW
from suckatash.modmat import modmatmul


def timeit(f, reps=3):
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


def bench_linear(m=4096, l=4096, k=1):
    he = LinearHE(m=m, n=1024, p=256, seed=1)
    rng = np.random.default_rng(0)
    W = rng.integers(0, 256, (l, m)).astype(np.uint32)
    X = rng.integers(0, 256, (m, k) if k > 1 else m).astype(np.uint32)
    Wf, Xf = W.astype(np.float64), X.astype(np.float64)

    t_plain, _ = timeit(lambda: Wf @ Xf)
    t_plain_mod, _ = timeit(lambda: modmatmul(W, X))
    t_hint, H = timeit(lambda: he.hint(W), reps=1)
    S = he.keygen(None if k == 1 else k)
    t_enc, C = timeit(lambda: he.encrypt(S, X))
    t_srv, Y = timeit(lambda: he.apply(W, C))
    t_dec, got = timeit(lambda: he.decrypt(S, H, Y))
    ok = (got == (W.astype(np.int64) @ X.astype(np.int64)) % 256).all()

    online = t_enc + t_srv + t_dec
    print(f"\nLinear: W is {l}x{m}, batch k={k}, n=1024   (correct: {bool(ok)})")
    print(f"  plaintext float64 matmul      {t_plain*1e3:9.2f} ms")
    print(f"  plaintext exact mod 2^32      {t_plain_mod*1e3:9.2f} ms")
    print(f"  client encrypt                {t_enc*1e3:9.2f} ms")
    print(f"  server W @ C (online)         {t_srv*1e3:9.2f} ms   {t_srv/t_plain:6.1f}x plaintext")
    print(f"  client decrypt                {t_dec*1e3:9.2f} ms")
    print(f"  online total                  {online*1e3:9.2f} ms   {online/t_plain:6.1f}x plaintext")
    print(f"  server hint W @ A (offline)   {t_hint*1e3:9.2f} ms   once per W, reusable for every query")
    print(f"  upload {C.nbytes/1e6:.2f} MB, download {Y.nbytes/1e6:.3f} MB + hint {H.nbytes/1e6:.1f} MB (once)")


def bench_gsw(n):
    gsw = GSW(n=n)
    s = gsw.keygen()
    a, b = gsw.encrypt(s, 1), gsw.encrypt(s, 0)
    t_and, c = timeit(lambda: gsw.AND(a, b), reps=2 if n <= 256 else 1)
    print(f"\nGSW n={n}: one AND gate {t_and*1e3:8.1f} ms   "
          f"ciphertext {a.nbytes/1e6:.1f} MB   (decrypts to {gsw.decrypt(s, c)})")


if __name__ == "__main__":
    print("suckatash benchmark (CPU, NumPy float64 BLAS)")
    bench_linear(k=1)
    bench_linear(k=64)
    bench_gsw(256)
    if "--gsw-secure" in sys.argv:
        bench_gsw(1024)
