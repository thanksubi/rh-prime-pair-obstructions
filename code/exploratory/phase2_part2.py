import math
import numpy as np
import sympy as sp

print("=" * 76)
print("EXPERIMENT 2.2: FINITE-LATTICE THETA-LIFT MATRIX MULTIPLICATION TEST")
print("=" * 76)
rng = np.random.default_rng(42)
A1 = rng.integers(-5, 6, size=(4, 4)).astype(object)
A2 = rng.integers(-5, 6, size=(4, 4)).astype(object)
# Scale A1 by 3*7*11 (inert in Q(i)) and A2 by 5*13*17 (split in Q(i))
M1 = A1 * (3 * 7 * 11)
M2 = A2 * (5 * 13 * 17)
M_prod = M1 @ M2
det1 = int(sp.Matrix(M1.tolist()).det())
det2 = int(sp.Matrix(M2.tolist()).det())
det_prod = int(sp.Matrix(M_prod.tolist()).det())
print(f"det(M1) = {det1}")
print(f"det(M2) = {det2}")
print(f"det(M1*M2) == det(M1)*det(M2): {det_prod == det1 * det2}")
print(f"log|det(M1*M2)| - (log|det(M1)| + log|det(M2)|) = {math.log(abs(det_prod)) - (math.log(abs(det1)) + math.log(abs(det2))):.2e}")

# Adversarial twist: What about the TRACE or ENTRYWISE norm of M1 * M2 instead of det?
# Check if tr(M1 * M2) or ||M1 * M2||_F^2 has any multiplicative coupling of primes!
# No: if p | M1 and q | M2, then p*q | EVERY entry of M1 * M2, so log(p*q) = log(p) + log(q) STILL ADDS!
g1 = math.gcd(*[int(x) for x in M1.flatten()])
g2 = math.gcd(*[int(x) for x in M2.flatten()])
gp = math.gcd(*[int(x) for x in M_prod.flatten()])
print(f"gcd(entries M1) = {g1}, gcd(entries M2) = {g2}, gcd(entries M1*M2) = {gp}")
print(f"g1*g2 divides gp: {gp % (g1 * g2) == 0} -> valuations STILL ADD linearly: v_p + v_q!")

print("\n" + "=" * 76)
print("EXPERIMENT 2.3: ONE-SIDED SIGN-SEPARATION TEST FOR DOUBLY-INERT TWIN PRIMES")
print("=" * 76)
Y_tp = 200_000
lam_tp = np.zeros(Y_tp + 3, dtype=np.float64)
for p in sp.primerange(2, Y_tp + 3):
    lp = math.log(p)
    pk = p
    while pk <= Y_tp + 2:
        lam_tp[pk] = lp
        pk *= p

w_tp = lam_tp[1:Y_tp+1] * lam_tp[3:Y_tp+3]
n_arr = np.arange(1, Y_tp + 1)
for d_val in [7, 23, 9239]:
    leg = np.array([0 if r == 0 else sp.legendre_symbol(r, d_val) for r in range(d_val)], dtype=np.float64)
    c_n = leg[n_arr % d_val]
    c_n2 = leg[(n_arr + 2) % d_val]
    t1 = float(np.sum(w_tp))
    t2 = float(np.sum(w_tp * c_n))
    t3 = float(np.sum(w_tp * c_n2))
    t4 = float(np.sum(w_tp * c_n * c_n2))
    td = float(np.sum(w_tp * (1 - c_n) * (1 - c_n2)))
    # Expected fraction of doubly inert pairs among admissible (r, r+2) mod d:
    adm = [r for r in range(1, d_val) if (r + 2) % d_val != 0]
    frac_both_inert = sum(1 for r in adm if leg[r] == -1 and leg[(r + 2) % d_val] == -1) / len(adm)
    print(f"  d={d_val:4d} (Y={Y_tp}): T_d={td:10.1f} | t1={t1:9.1f}, t2={t2:+8.1f}, t3={t3:+8.1f}, t4={t4:+8.1f}")
    print(f"         ratio T_d / t1 = {td/t1:.4f} (expected 4 * {frac_both_inert:.4f} = {4*frac_both_inert:.4f})")

print("\n" + "=" * 76)
print("EXPERIMENT 2.4: CAN THE BEHREND SPHERE (G16) INTERACT WITH TWIN PRIMES?")
print("=" * 76)
# In Alpoge-Claude (Askianakis Sec. 5, G16), Behrend's sphere of digits builds a dense subset
# T subset [0, B^s) avoiding weighted 3-term linear relations j(t2 - t1) = i(t3 - t1).
# Question: Does avoiding 3-term weighted relations help or obstruct Twin Primes (2-term shift t2 - t1 = 2)?
# Check: In our verified Behrend set (s=3, d=4, L=2, B=13, |T|=6), how many pairs have t2 - t1 = 2?
s, d, L, B = 3, 4, 2, 13
from collections import defaultdict
buckets = defaultdict(list)
for u0 in range(d):
    for u1 in range(d):
        for u2 in range(d):
            buckets[u0*u0 + u1*u1 + u2*u2].append(u0 + u1*B + u2*(B**2))
best_r2, T = max(buckets.items(), key=lambda kv: len(kv[1]))
T_sorted = sorted(T)
diffs = [T_sorted[j] - T_sorted[i] for i in range(len(T_sorted)) for j in range(i+1, len(T_sorted))]
print(f"Behrend sphere T (r^2={best_r2}): {T_sorted}")
print(f"Pairwise differences in T: {sorted(set(diffs))[:15]}")
print("Structural observation: Behrend's sphere avoids 3-term linear equations (complexity 1),")
print("which is used to bound orbit intersections in the Iwasawa tower; Twin Primes is a 2-term")
print("linear equation in primes (infinite Gowers complexity because x and x+2 have only 1 free parameter).")
