"""
Standalone tests. Run:   python tests/test_suckatash.py
No test framework; each check prints PASS/FAIL and the script exits nonzero on failure.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from suckatash import modmatmul, LinearHE, GSW
from suckatash.modmat import modmatmul_small

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def ref_modmatmul(X, Y):
    """Slow exact reference with Python big ints (object dtype)."""
    return (X.astype(object) @ Y.astype(object)) % (1 << 32)


def test_modmatmul():
    print("modmatmul")
    rng = np.random.default_rng(1)
    for (a, k, b) in [(3, 5, 4), (17, 300, 9), (8, 4096, 3)]:
        X = rng.integers(0, 1 << 32, (a, k), dtype=np.uint64).astype(np.uint32)
        Y = rng.integers(0, 1 << 32, (k, b), dtype=np.uint64).astype(np.uint32)
        got = modmatmul(X, Y).astype(object)
        check(f"uint32 x uint32 {a}x{k}x{b}", (got == ref_modmatmul(X, Y)).all())
    X = np.full((2, 1 << 20), 0xFFFFFFFF, dtype=np.uint32)        # worst case, max inner dim
    Y = np.full((1 << 20,), 0xFFFFFFFF, dtype=np.uint32)
    want = ((0xFFFFFFFF ** 2) * (1 << 20)) % (1 << 32)
    check("all-ones worst case, K = 2^20", int(modmatmul(X, Y)[0]) == want)
    Ys = rng.integers(0, 16, (300, 7)).astype(np.uint32)            # small-digit fast path
    Xs = rng.integers(0, 1 << 32, (5, 300), dtype=np.uint64).astype(np.uint32)
    check("small right operand path", (modmatmul(Xs, Ys).astype(object) == ref_modmatmul(Xs, Ys)).all())


def test_linear():
    print("LinearHE (n=1024)")
    m, l, k = 2048, 64, 8
    he = LinearHE(m=m, n=1024, p=256, seed=42)
    rng = np.random.default_rng(2)
    W = rng.integers(0, 256, (l, m)).astype(np.uint32)
    X = rng.integers(0, 256, (m, k)).astype(np.uint32)
    S = he.keygen(k)
    C = he.encrypt(S, X)
    H = he.hint(W)
    Y = he.apply(W, C)
    want = (W.astype(np.int64) @ X.astype(np.int64)) % 256
    got = he.decrypt(S, H, Y)
    check("batched W @ X under encryption", (got == want).all())
    nb, budget = he.noise_bits(S, H, Y, want)
    check("noise under budget", nb < budget, f"noise 2^{nb:.1f} vs budget 2^{budget:.0f}")
    check("ciphertext looks random (no plaintext leak)",
          abs(float(C.astype(np.float64).mean()) / 2**32 - 0.5) < 0.01)


def test_gsw_gates():
    print("GSW gates (toy n=256)")
    gsw = GSW(n=256)
    s = gsw.keygen()
    C = gsw.encrypt(s, 1)
    D = gsw.decompose(C)
    check("balanced digits in [-B/2, B/2)", int(D.min()) >= -gsw.B // 2 and int(D.max()) < gsw.B // 2)
    check("G * G^-1(C) == C (mod 2^32)", (modmatmul_small(gsw.G, D) == C).all())
    enc = {0: gsw.encrypt(s, 0), 1: gsw.encrypt(s, 1)}
    ok = True
    for a in (0, 1):
        for b in (0, 1):
            ok &= gsw.decrypt(s, gsw.AND(enc[a], enc[b])) == (a & b)
            ok &= gsw.decrypt(s, gsw.XOR(enc[a], enc[b])) == (a ^ b)
        ok &= gsw.decrypt(s, gsw.NOT(enc[a])) == 1 - a
    check("AND / XOR / NOT truth tables", bool(ok))


def test_adder():
    print("8-bit encrypted adder (toy n=256)")
    gsw = GSW(n=256)
    s = gsw.keygen()
    rng = np.random.default_rng(3)
    all_ok = True
    worst = 0.0
    for _ in range(3):
        x, y = int(rng.integers(256)), int(rng.integers(256))
        A = [gsw.encrypt(s, (x >> i) & 1) for i in range(8)]
        B = [gsw.encrypt(s, (y >> i) & 1) for i in range(8)]
        out = gsw.add_bits(A, B, s)
        z = sum(gsw.decrypt(s, c) << i for i, c in enumerate(out))
        all_ok &= z == x + y
        worst = max(worst, max(gsw.noise_bits(s, c)[0] for c in out))
    check("x + y correct for 3 random byte pairs", all_ok, f"worst noise 2^{worst:.1f} vs budget 2^27")


if __name__ == "__main__":
    t0 = time.time()
    test_modmatmul()
    test_linear()
    test_gsw_gates()
    test_adder()
    print(f"\n{'ALL PASSED' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}  ({time.time() - t0:.1f}s)")
    sys.exit(1 if FAILS else 0)
