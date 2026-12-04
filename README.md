# suckatash

**Matrix-native, ring-free, leveled homomorphic encryption. A research prototype.**

> ⚠️ **Not secure for real use.** No security proof, no audit, non-cryptographic PRNG,
> rounded-Gaussian noise, and the GSW demo runs at a toy dimension (n = 256).
> It exists to show where the time and the noise go, not to protect anything.

## The idea

Most practical FHE (BGV, BFV, CKKS, and TFHE's bootstrapping) is built on **Ring-LWE**:
lattices with extra algebraic structure that shrink ciphertexts and make multiplication
fast with the NTT. In November 2026 a new theoretical quantum attack was published
against certain structured (Ring-/Module-LWE) problems, while companion results
*raised* confidence in plain, unstructured LWE.

suckatash goes the other way:

1. **No rings.** Security rests on plain LWE, the most studied lattice assumption.
2. **Everything is a matmul.** Plain LWE is just matrix arithmetic, which is exactly
   what BLAS, GPUs and tensor cores are built for.
3. **q = 2³².** Reduction mod q is free uint32 overflow.
4. **Leveled, no bootstrapping.** Size the noise budget for a known circuit depth and
   never pay for bootstrapping.

None of the parts are new: Regev (2005), GSW (2013), SimplePIR (2022). The bet is the
combination, aimed at commodity matmul hardware.

## The math

Every ciphertext hides a message under a noisy linear equation (all mod q = 2³²):

```
b = <a, s> + e + Δ·m
```

| symbol | meaning |
|---|---|
| `a` | public uniform vector (rows of a matrix `A`, expanded from a short seed) |
| `s` | secret key |
| `e` | small Gaussian noise, σ = 6.4. This *is* the security: without it, `s` falls to linear algebra |
| `Δ` | scale `q/p` lifting the message above the noise |
| `p` | plaintext modulus |

Decrypt: `b − <a,s> = Δm + e`, round to the nearest multiple of `Δ`. Works while `|e| < Δ/2`.
**The noise budget is the whole game:** additions add noise, multiplications multiply it.

### Part 1: linear HE (`suckatash/linear.py`)

Client has private `x`; server has plaintext matrix `W` (a model layer, a database).

```
encrypt   C = A S + E + Δ X            S: one FRESH secret column per vector
server    Y = W C = (W A) S + W E + Δ (W X)
hint      H = W A                      offline, once per W, reusable forever
decrypt   Y − H S = W E + Δ (W X)  →  round  →  W X mod p
```

Parameters n = 1024, q = 2³², σ = 6.4 follow SimplePIR, whose authors estimate ~128-bit
security. That estimate is theirs, not re-derived here.

### Part 2: encrypted gates (`suckatash/gsw.py`)

GSW ciphertexts are matrices: `C = [A ; sᵀA + eᵀ] + μG`, where `G = I ⊗ (1, B, …, B^(ℓ−1))`
is the gadget matrix (B = 16, ℓ = 8). With `t = (−s, 1)`: `tᵀC = eᵀ + μ·tᵀG`.

```
C1 ⊡ C2 = C1 · G⁻¹(C2)          G⁻¹ = base-B digit decomposition (an N×N matrix of small digits)

tᵀ(C1 ⊡ C2) = e1ᵀ·G⁻¹(C2)  +  μ1·e2ᵀ  +  μ1μ2·tᵀG
              └─ e1 grows ─┘   └ e2 passes ┘
                ~√N·B×           through
```

**Keep the deep ciphertext on the right** and noise grows *additively*:

![noise chain](examples/noise_chain.png)

Same gates, same keys, 60 ANDs: right-deep noise goes 2^12.5 → 2^15.2; left-deep dies at step 3.

Gates: `NOT a = G − a`, `AND = ⊡`, `XOR = a + b − 2(a⊡b)`. The 8-bit adder uses 2 multiplies
per bit (`carry = ab + (a⊕b)c` works as plain addition, since `ab` and `a⊕b` are never both 1).

**Bug worth knowing about:** the first version used unsigned digits (0..15, mean 7.5). Every
product then picked up a shared noise offset `Σe · 7.5`, which the next multiply summed N times
(mean noise 2.6×10⁷; adder failed). **Balanced digits in [−8, 8)** have mean zero and fix it.
That's why every serious GSW/TFHE implementation uses them.

### Exact mod-2³² matmul on float hardware (`suckatash/modmat.py`)

Integer matmul doesn't hit the fast BLAS/tensor-core paths, so split each uint32 into 16-bit limbs:

```
x·y mod 2³² = x_lo·y_lo + 2¹⁶(x_lo·y_hi + x_hi·y_lo)        (x_hi·y_hi·2³² vanishes)
```

Each limb product < 2³², summed K ≤ 2²⁰ times stays < 2⁵³: **exact in float64**.
3 float matmuls in general; 2 when one side is small (gadget digits, weights).

## Results (2-core cloud CPU, NumPy)

```
Linear, W 4096×4096, n = 1024, all outputs correct
                          k = 1 vector     k = 64 batch
plaintext float64          9.1 ms            55 ms
server online             75 ms  (8.3×)     165 ms (3.0×)
online total             110 ms  (12×)      281 ms (5.1×)
hint W·A (offline, once)  1.4 s              1.4 s
upload / download        16 KB / 16 KB      1 MB / 1 MB    (+ 16.8 MB hint once)

GSW one AND gate:  n = 256 (toy)   108 ms,  ciphertext 2.1 MB
                   n = 1024       5.7 s,   ciphertext 33.6 MB
```

**Honest reading:**

- **Linear part:** 3–12× over plaintext for encrypted matrix-vector work. General FHE is
  typically quoted at 1,000–10,000× on CPUs. But that comparison is unfair in suckatash's
  favor: this part only does linear maps with a plaintext W.
- **Gates:** much **slower** than TFHE per gate (TFHE bootstraps a gate in roughly ms on CPU).
  Unstructured GSW ciphertexts are huge (N = (n+1)·ℓ = 8200 columns at n = 1024). The upside is
  long additive-noise chains with zero bootstrapping, and a cost that's 100% matmul.

## Run it

```bash
pip install numpy matplotlib        # matplotlib only for the plot
python tests/test_suckatash.py      # standalone tests, no framework
python examples/demo.py             # noise readouts, encrypted adder, plot
python bench.py                     # add --gsw-secure for an n = 1024 gate (~2 GB RAM)
```

## Roadmap

- **GPU:** the limb trick maps to int8 tensor cores (`torch._int_mm`) with 8-bit limbs; float64
  is slow on consumer GPUs, so this needs the int8 path, not a straight CuPy port.
- **Real crypto plumbing:** AES-CTR/SHAKE seed expansion, CSPRNG, discrete Gaussian sampler,
  parameter estimates with the lattice-estimator.
- **Public-key mode** and ciphertext-ciphertext linear ops.
- **Encrypted nonlinearity:** use GSW gates (or a lookup) for ReLU/compare between linear layers.
- **Smaller GSW:** approximate gadget decomposition (drop low digits) to cut N.

## Credits

Regev, *On lattices, learning with errors…* (2005) ·
Gentry, Sahai, Waters, *Homomorphic encryption from LWE* (2013) ·
Henzinger, Hong, Corrigan-Gibbs, Meiklejohn, Vaikuntanathan, *One Server for the Price of Two: SimplePIR* (2022).

MIT License.
