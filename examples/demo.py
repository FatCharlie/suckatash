"""
suckatash demo: watch the noise budget.

    python examples/demo.py            # also writes examples/noise_chain.png if matplotlib is installed
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from suckatash import LinearHE, GSW


def bar(nb, budget, width=40):
    fill = int(width * min(nb, budget) / budget)
    return "#" * fill + "." * (width - fill)


def demo_linear():
    print("=" * 70)
    print("1) Encrypted matrix-vector product (plain LWE, n=1024)")
    print("=" * 70)
    m, l = 4096, 16
    he = LinearHE(m=m, n=1024, p=256, seed=7)
    rng = np.random.default_rng(0)
    W = rng.integers(0, 256, (l, m)).astype(np.uint32)     # server's private weights
    x = rng.integers(0, 256, m).astype(np.uint32)          # client's private input

    s = he.keygen()
    c = he.encrypt(s, x)            # client -> server: looks uniformly random
    H = he.hint(W)                  # server, offline, once per W
    y = he.apply(W, c)              # server, online: one matvec
    got = he.decrypt(s, H, y)       # client
    want = (W.astype(np.int64) @ x.astype(np.int64)) % 256
    nb, budget = he.noise_bits(s, H, y, want)

    print(f"  input x (first 8)   : {x[:8].tolist()}")
    print(f"  ciphertext (first 3): {c[:3].tolist()}   <- server sees only this")
    print(f"  decrypted  W x mod p: {got[:8].tolist()}")
    print(f"  plaintext  W x mod p: {want[:8].tolist()}")
    print(f"  all {l} outputs match: {bool((got == want).all())}")
    print(f"  noise 2^{nb:.1f} / budget 2^{budget:.0f}  [{bar(nb, budget)}]\n")


def demo_chain(gsw, s, steps=60):
    print("=" * 70)
    print(f"2) AND chain of {steps} encrypted 1-bits (GSW, toy n={gsw.n})")
    print("   same gates, two operand orders: deep ciphertext on the RIGHT vs LEFT")
    print("=" * 70)
    one = lambda: gsw.encrypt(s, 1)
    right, left = one(), one()
    hist_r, hist_l = [], []
    left_dead_at = None
    for i in range(1, steps + 1):
        right = gsw.mul(one(), right)            # fresh (.) deep  -> additive noise
        hist_r.append(gsw.noise_bits(s, right)[0])
        if left_dead_at is None:
            left = gsw.mul(left, one())          # deep (.) fresh  -> multiplicative noise
            nb = gsw.noise_bits(s, left)[0]
            hist_l.append(nb)
            if nb >= 27 or gsw.decrypt(s, left) != 1:
                left_dead_at = i
    budget = 27.0
    for i in [1, 2, 3, 5, 10, 20, 40, steps]:
        if i <= steps:
            l_txt = f"2^{hist_l[i-1]:5.1f}" if i <= len(hist_l) else "  dead  "
            print(f"  step {i:3d}   right-deep 2^{hist_r[i-1]:5.1f} [{bar(hist_r[i-1], budget, 25)}]"
                  f"   left-deep {l_txt}")
    print(f"  right-deep result still decrypts to {gsw.decrypt(s, right)} after {steps} ANDs")
    print(f"  left-deep chain ran out of budget at step {left_dead_at}\n")
    return hist_r, hist_l


def demo_adder(gsw, s):
    print("=" * 70)
    print("3) 8-bit adder on encrypted bytes (16 multiplies, no bootstrapping)")
    print("=" * 70)
    x, y = 173, 94
    A = [gsw.encrypt(s, (x >> i) & 1) for i in range(8)]
    B = [gsw.encrypt(s, (y >> i) & 1) for i in range(8)]
    out = gsw.add_bits(A, B, s)
    z = sum(gsw.decrypt(s, c) << i for i, c in enumerate(out))
    print(f"  {x} + {y} = {z}   (expected {x + y})")
    for i, c in enumerate(out):
        nb, budget = gsw.noise_bits(s, c)
        print(f"  bit {i}: noise 2^{nb:4.1f}  [{bar(nb, budget, 30)}]")
    print()


def plot(hist_r, hist_l):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(range(1, len(hist_r) + 1), hist_r, "o-", ms=3, label="deep ciphertext on the RIGHT (additive)")
    ax.plot(range(1, len(hist_l) + 1), hist_l, "s-", ms=4, label="deep ciphertext on the LEFT (multiplicative)")
    ax.axhline(27, color="red", ls="--", label="budget 2^27: decryption fails above this")
    ax.set_xlabel("number of ANDs in the chain")
    ax.set_ylabel("log2 |noise|")
    ax.set_title("GSW noise growth: operand order is everything")
    ax.grid(alpha=0.3)
    ax.legend()
    path = os.path.join(os.path.dirname(__file__), "noise_chain.png")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"plot saved to {path}")


if __name__ == "__main__":
    demo_linear()
    gsw = GSW(n=256)
    s = gsw.keygen()
    hr, hl = demo_chain(gsw, s)
    demo_adder(gsw, s)
    plot(hr, hl)
