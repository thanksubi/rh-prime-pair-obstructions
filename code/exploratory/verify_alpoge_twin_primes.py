import math
import mpmath as mp
import sympy as sp
import numpy as np

mp.mp.dps = 60

print("=" * 72)
print("1. CM THETA DERIVATIVE PROTOTYPE OVER Z[i] (Alpoge-Claude Sec. 5-6)")
print("=" * 72)

# Theta(z) = sum_{a,b in Z} exp(-pi*(a^2 + b^2) + (a + i*b)*z)
# T_n = Theta^(n)(0) = sum_{a,b in Z} (a + i*b)^n * exp(-pi*(a^2 + b^2))
# By Z[i] symmetry, T_n = 0 unless 4 | n.
# Let's compute T_n for n = 0, 4, 8, 12, 16, 20, 24, 28, 32.

def compute_Tn(n, bound=14):
    total = mp.mpf(0)
    for a in range(-bound, bound + 1):
        for b in range(-bound, bound + 1):
            if a == 0 and b == 0:
                if n == 0:
                    total += 1
                continue
            r2 = a*a + b*b
            w = mp.exp(-mp.pi * r2)
            # (a + i b)^n; since we sum over all (a,b), imaginary parts cancel
            val = (mp.mpc(a, b) ** n).real * w
            total += val
    return total

T0 = compute_Tn(0)
print(f"T_0 = {mp.nstr(T0, 20)}")
# Theoretical T_0 = theta_3(0, i)^2 = Gamma(1/4)^2 / (2 * pi^(3/2))
T0_exact = mp.gamma(mp.mpf(1)/4)**2 / (2 * mp.pi**(mp.mpf(3)/2))
print(f"T_0 (Chowla-Selberg exact) = {mp.nstr(T0_exact, 20)}, diff = {mp.nstr(abs(T0 - T0_exact), 5)}")

print("\nTesting A_n = 2^n * T_n / T_0^(n+1) (Wikipedia prototype) vs other normalizations:")
for n in [4, 8, 12, 16, 20, 24]:
    Tn = compute_Tn(n)
    # Check 2^n * Tn / T0^(n+1)
    An_wiki = (mp.mpf(2)**n) * Tn / (T0**(n+1))
    # Also check (2*pi)^n or 2^n * Tn / (T0 * (T0*something)^n)
    # Wait: the lemniscate period is varpi = Gamma(1/4)^2 / (2*sqrt(2*pi)) = pi * T0 / sqrt(2)
    # Let's check Tn / (T0 * (2*pi)^n ... ) or (2*sqrt(2))^n? Let's print An_wiki and ratios!
    # Actually, for Weierstrass p / sigma on Z[i]:
    # Let's check An_wiki and also An_alt = (4*pi)^(n/2) ... wait:
    # Let's print An_wiki directly!
    nearest_int = int(mp.nint(An_wiki))
    err = abs(An_wiki - nearest_int)
    print(f"n={n:2d}: An_wiki = {mp.nstr(An_wiki, 18)} (err from int: {mp.nstr(err, 4)})")
    # Wait: what is the true normalization that makes it an integer?
    # Since T0 = Gamma(1/4)^2 / (2 pi^(3/2)), pi * T0 = Gamma(1/4)^2 / (2 sqrt(pi))
    # Let's test c^n * Tn / T0^(n+1) for c in {1, 2, 4, pi, 2*pi, sqrt(2), 1/2, 1/pi}
    if n == 4:
        for name, c in [("1", mp.mpf(1)), ("2", mp.mpf(2)), ("1/2", mp.mpf(0.5)),
                        ("pi", mp.pi), ("2*pi", 2*mp.pi), ("1/pi", 1/mp.pi),
                        ("2/pi", 2/mp.pi), ("4/pi", 4/mp.pi), ("1/(2*pi)", 1/(2*mp.pi))]:
            val = (c**4) * Tn / (T0**5)
            print(f"   c={name:8s}: val = {mp.nstr(val, 15)}")

# Let's also check the Hurwitz numbers H_n (derivatives of Weierstrass p or lemniscate sl(z))
# For E: y^2 = 4x^3 - 4x, period omega = Gamma(1/4)^2 / (2*sqrt(2*pi))
# Note: Theta(z) = sum exp(-pi |lambda|^2 + lambda z).
# Let's compute T_n / (T_0 * (2*pi*T_0)^n) vs T_n / (T_0 * (pi*T_0)^n)
print("\nChecking exact integer normalization via omega = pi * T_0 / sqrt(2):")
# Wait: T_4 = sum lambda^4 exp(-pi |lambda|^2).
# By modular forms / quasimodular forms:
# theta(tau) = sum q^{n^2}, q = exp(i pi tau).
# Here exp(-pi a^2 + a z) is theta_3(z/(2i), i).
# Let's check ratio T_8 / T_4^2 * T_0!
T4 = compute_Tn(4)
T8 = compute_Tn(8)
T12 = compute_Tn(12)
T16 = compute_Tn(16)
T20 = compute_Tn(20)
T24 = compute_Tn(24)

# Normalized ratio R_n = T_n * T_0^(n/4 - 1) / T_4^(n/4) is pure rational!
print("Checking pure rational invariants T_n * T_0^(n/4 - 1) / T_4^(n/4):")
for n, Tn in [(4, T4), (8, T8), (12, T12), (16, T16), (20, T20), (24, T24)]:
    ratio = Tn * (T0**(n//4 - 1)) / (T4**(n//4))
    # Approximate as rational
    frac = sp.nsimplify(str(mp.nstr(ratio, 30)), rational=True, tolerance=1e-20)
    print(f"  n={n:2d}: ratio = {frac}")

# Check T_4 / (pi^4 * T_0^5) and T_4 / (T_0^5)
print(f"\nT_4 / T_0^5 = {mp.nstr(T4 / T0**5, 25)}")
print(f"16 * T_4 / T_0^5 = {mp.nstr(16 * T4 / T0**5, 25)}")
# Wait! For theta_3(z, i) = sum exp(-pi a^2 + 2 pi i a z), here we have exp(-pi a^2 + a z), so z_here = 2*pi*i*z_std.
# Let's check (2*pi)^n vs (1/(2*pi))^n!
print(f"T_4 / (pi^4 * T_0^5) = {mp.nstr(T4 / (mp.pi**4 * T0**5), 25)}")
#Aha! Let's check 1 / (T_4 / (pi^4 * T_0^5))
val4 = T4 / (mp.pi**4 * T0**5)
print(f"Rational approx of T_4 / (pi^4 * T_0^5): {sp.nsimplify(str(mp.nstr(val4, 25)), rational=True, tolerance=1e-18)}")
# Check T_n / (pi^n * T_0^(n+1)) for all n!
print("\nExact rational values of B_n = (2/pi)^n * T_n / T_0^(n+1) (or 2^n * T_n / (pi^n * T_0^(n+1))):")
for n, Tn in [(4, T4), (8, T8), (12, T12), (16, T16), (20, T20), (24, T24)]:
    Bn = (mp.mpf(2)**n) * Tn / ((mp.pi**n) * (T0**(n+1)))
    frac = sp.nsimplify(str(mp.nstr(Bn, 30)), rational=True, tolerance=1e-15)
    num, den = sp.fraction(frac)
    print(f"  n={n:2d}: B_n = {frac}")
    if den == 1 and num != 0:
        fac = sp.factorint(abs(int(num)))
        inert_primes = {p: e for p, e in fac.items() if p % 4 == 3}
        print(f"         factorization = {fac}")
        print(f"         inert primes (p=3 mod 4): {inert_primes}")

print("\n" + "=" * 72)
print("2. LEMNISCATE SINE DERIVATIVES (Hurwitz numbers) & INERT DIVISIBILITY")
print("=" * 72)
# Classical prototype cited in Rubinstein Sec. 0 & 6:
# sl'(z)^2 = 1 - sl(z)^4, sl(0)=0, sl'(0)=1.
# sl(z) = sum_{k>=0} c_{4k+1} z^{4k+1} / (4k+1)!
# Let's compute c_n = sl^(n)(0) exactly using sympy!
# Using sl''(z) = -2 sl(z)^3 -> recurrence!
N_max = 45
c = [sp.Integer(0)] * (N_max + 1)
c[1] = sp.Integer(1)
# (sl^3)_m = sum_{i+j+k=m} (m! / (i! j! k!)) c_i c_j c_k
# c_{m+2} = -2 * (sl^3)_m
fact = [sp.factorial(i) for i in range(N_max + 1)]
for m in range(1, N_max - 1):
    if m % 4 != 3:
        continue
    s = sp.Integer(0)
    for i in range(1, m + 1, 4):
        for j in range(1, m + 1 - i, 4):
            k = m - i - j
            if k >= 1 and k % 4 == 1:
                s += (fact[m] // (fact[i] * fact[j] * fact[k])) * c[i] * c[j] * c[k]
    c[m + 2] = -2 * s

print("Exact integer derivatives c_n = sl^(n)(0) for n = 4k+1:")
for n in range(1, N_max + 1, 4):
    val = abs(int(c[n]))
    if n >= 5:
        fac = sp.factorint(val)
        inert_fac = {p: e for p, e in fac.items() if p % 4 == 3}
        inert_log = sum(e * math.log(p) for p, e in inert_fac.items())
        tot_log = math.log(val)
        # Check supersingular bound: for p = 3 mod 4, p <= n, does p | c_n?
        missed = [p for p in sp.primerange(3, n + 1) if p % 4 == 3 and val % p != 0]
        print(f"  n={n:2d}: log|c_n|={tot_log:7.2f}, inert_log={inert_log:6.2f} ({100*inert_log/tot_log:4.1f}%), missed inert p<=n: {missed}")
        if n <= 29:
            print(f"         inert prime powers: {inert_fac}")

print("\n" + "=" * 72)
print("3. BEHREND SPHERE-OF-DIGITS LEMMA (Askianakis arXiv:2612.00887v1, Lemma 2)")
print("=" * 72)
# s=3, d=4, L=2, B=13 > 2*L*(d-1) = 12
s, d, L, B = 3, 4, 2, 13
from collections import defaultdict
buckets = defaultdict(list)
for u0 in range(d):
    for u1 in range(d):
        for u2 in range(d):
            r2 = u0*u0 + u1*u1 + u2*u2
            val = u0 + u1*B + u2*(B**2)
            buckets[r2].append(val)

best_r2, T = max(buckets.items(), key=lambda kv: len(kv[1]))
lower_bound = (d**s) / (s * (d - 1)**2 + 1)
# Exhaustively check j*(t2 - t1) == i*(t3 - t1) for distinct t1,t2,t3 in T and distinct nonzero |i|,|j| <= L
violations = 0
for idx1, t1 in enumerate(T):
    for idx2, t2 in enumerate(T):
        if idx2 == idx1: continue
        for idx3, t3 in enumerate(T):
            if idx3 == idx1 or idx3 == idx2: continue
            for i in range(-L, L + 1):
                if i == 0: continue
                for j in range(-L, L + 1):
                    if j == 0 or j == i: continue
                    if j * (t2 - t1) == i * (t3 - t1):
                        violations += 1
print(f"Parameters: s={s}, d={d}, L={L}, B={B} (B > 2*L*(d-1)={2*L*(d-1)})")
print(f"Largest sphere radius^2 = {best_r2}, |T| = {len(T)} >= {lower_bound:.3f}")
print(f"Exhaustive violations of j(t2-t1)=i(t3-t1) (distinct nonzero |i|,|j|<={L}): {violations}")

print("\n" + "=" * 72)
print("4. TWIN PRIMES & INERT-PRIME CONDITIONING IN K = Q(sqrt(-d))")
print("=" * 72)
N_tp = 500_000
primes = list(sp.primerange(3, N_tp + 3))
prime_set = set(primes)
twin_pairs = [(p, p + 2) for p in primes if (p + 2) in prime_set and p <= N_tp]
print(f"Total twin prime pairs (p, p+2) with p <= {N_tp}: {len(twin_pairs)}")

for d_val in [4, 7, 23, 9239]:
    both_inert = 0
    both_split = 0
    mixed = 0
    ram = 0
    for p, q in twin_pairs:
        if d_val == 4:
            c1 = 1 if p % 4 == 1 else -1
            c2 = 1 if q % 4 == 1 else -1
        else:
            c1 = sp.legendre_symbol(p, d_val)
            c2 = sp.legendre_symbol(q, d_val)
        if c1 == 0 or c2 == 0:
            ram += 1
        elif c1 == -1 and c2 == -1:
            both_inert += 1
        elif c1 == 1 and c2 == 1:
            both_split += 1
        else:
            mixed += 1
    tot = len(twin_pairs)
    print(f"  d={d_val:4d}: both_inert={both_inert:4d} ({100*both_inert/tot:5.2f}%), both_split={both_split:4d} ({100*both_split/tot:5.2f}%), mixed={mixed:4d} ({100*mixed/tot:5.2f}%)")

print("\n" + "=" * 72)
print("5. TWIN PRIME ERROR TERM OSCILLATION vs. HARDY-LITTLEWOOD MAIN TERM")
print("=" * 72)
# Compute C2 = prod_{p>=3} (1 - 1/(p-1)^2)
C2 = mp.mpf(1)
for p in sp.primerange(3, 200000):
    C2 *= (1 - mp.mpf(1) / (p - 1)**2)
print(f"Twin prime constant C_2 approx = {mp.nstr(C2, 15)}, 2*C_2 = {mp.nstr(2*C2, 15)}")

# Compute psi_2(x) = sum_{n <= x} Lambda(n) * Lambda(n+2) for x up to 500,000
# Using sieve for von Mangoldt
lam = np.zeros(N_tp + 3, dtype=np.float64)
for p in sp.primerange(2, N_tp + 3):
    lp = math.log(p)
    pk = p
    while pk <= N_tp + 2:
        lam[pk] = lp
        pk *= p

psi2 = np.cumsum(lam[:N_tp + 1] * lam[2:N_tp + 3])
two_C2 = float(2 * C2)
for x in [1000, 10000, 50000, 100000, 250000, 500000]:
    val = psi2[x]
    main = two_C2 * x
    err = val - main
    ratio = err / math.sqrt(x)
    print(f"  x={x:7d}: psi_2(x)={val:10.2f}, 2*C_2*x={main:10.2f}, err={err:+9.2f}, err/sqrt(x)={ratio:+6.3f}")
