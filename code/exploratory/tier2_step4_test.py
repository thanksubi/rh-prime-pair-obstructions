import math
import mpmath as mp
import sympy as sp

print("=" * 76)
print("TIER 2 STEP 4 TEST: LOCAL SPLITTING & FORMAL GROUP HEIGHT ON E_0 = Q(sqrt(-3), sqrt(-7))")
print("=" * 76)

# Check local splitting of primes p in E_0 / E_0^+ / Q:
#   K = Q(sqrt(-3)), K' = Q(sqrt(-7)), E_0^+ = Q(sqrt(21)), E_0 = K*K'
# A prime p_0 of E_0^+ gives SUPERSINGULAR reduction for a unitary group U(V) over E_0/E_0^+
# ONLY IF p_0 is INERT in E_0 / E_0^+ (so Frob_{p_0} = complex conjugation c = (-1, -1) in Gal(E_0/Q))!
# Let's check ALL four Frobenius types in Gal(E_0/Q) = {(+1,+1), (+1,-1), (-1,+1), (-1,-1)}!

print("Frobenius classification in Gal(E_0/Q) = Gal(K/Q) x Gal(K'/Q):")
types = [
    ("(+1, +1)", "splits in K, splits in K'", "splits in E_0^+, splits in E_0/E_0^+", "psi_6 nontrivial, ORDINARY in both K and K'"),
    ("(+1, -1)", "splits in K, INERT in K'",  "INERT in E_0^+, SPLITS in E_0/E_0^+!", "psi_6 nontrivial, U(V)_{p_0} = GL_n(Q_{p^2}) SPLIT!"),
    ("(-1, +1)", "INERT in K, splits in K'",  "INERT in E_0^+, SPLITS in E_0/E_0^+!", "psi_6 = +1 TRIVIAL, U(V)_{p_0} = GL_n(Q_{p^2}) SPLIT!"),
    ("(-1, -1)", "INERT in K, INERT in K'",   "splits in E_0^+, INERT in E_0/E_0^+!", "psi_6 = +1 TRIVIAL! (Frob = c, SUPERSINGULAR!)"),
]
for frob, k_beh, e0_beh, verdict in types:
    print(f"  Frob={frob}: {k_beh:26s} | {e0_beh:37s} | {verdict}")

print("\nVerify concretely on primes 5 <= p <= 100:")
for p in sp.primerange(5, 100):
    if p == 7: continue
    c_K  = int(sp.legendre_symbol(-3, p))
    c_Kp = int(sp.legendre_symbol(-7, p))
    c_E0p = int(sp.legendre_symbol(21, p))
    # In E_0/E_0^+, a prime p_0 above p is INERT in E_0/E_0^+ iff Frob_p = (-1, -1)!
    is_inert_E0_over_E0p = (c_K == -1 and c_Kp == -1)
    # Is psi_6 nontrivial possible? Only if c_K == +1!
    psi3_nontrivial_possible = (c_K == 1)
    if p in [5, 11, 13, 17, 19, 23, 29, 31, 37, 43]:
        psi3_val = "trivial(1)" if c_K == -1 else ("1 (a^2+27b^2)" if pow(2, (p-1)//3, p) == 1 else "omega/omega^2")
        print(f"  p={p:2d}: (-3/p)={c_K:+d}, (-7/p)={c_Kp:+d}, (21/p)={c_E0p:+d} | inert in E_0/E_0^+: {str(is_inert_E0_over_E0p):5s} | psi_6: {psi3_val}")

# Check intersection of (inert in E_0/E_0^+) AND (psi_6 nontrivial) up to p = 10,000!
both_count = 0
for p in sp.primerange(5, 10000):
    if p == 7: continue
    if int(sp.legendre_symbol(-3, p)) == -1 and int(sp.legendre_symbol(-7, p)) == -1:
        # Here p is inert in K, so psi_6((p)) = 1 ALWAYS!
        pass
    elif int(sp.legendre_symbol(-3, p)) == 1 and int(sp.legendre_symbol(-7, p)) == -1:
        # Here psi_6 can be nontrivial, check if inert in E_0/E_0^+: NEVER, because (21/p) = -1 -> splits in E_0/E_0^+!
        if int(sp.legendre_symbol(21, p)) == 1:
            both_count += 1
print(f"\nExhaustive check (p < 10,000): primes that are BOTH inert in E_0/E_0^+ AND have nontrivial psi_6: {both_count}")

print("\n" + "=" * 76)
print("EXPERIMENT 4.2: NON-SPLIT PSI_3-TWISTED THETA DERIVATIVES ON E_0")
print("  Checking whether twisting by psi_6 on Cl(-108) produces ANY differential p-adic divisibility")
print("=" * 76)

# Consider the three ideal-class lattices of disc -108 in K = Q(sqrt(-3)):
#   a_0: x^2 + 27*y^2  (class 0, weight +1)
#   a_1: 4*x^2 + 2*x*y + 7*y^2 (class 1, weight omega)
#   a_2: 4*x^2 - 2*x*y + 7*y^2 (class 2, weight omega^2)
# Notice that psi_6(a_0) + psi_6(a_1) + psi_6(a_2) = 1 + omega + omega^2 = 0,
# and for real part: Re(psi_6(a_0)) = 1, Re(psi_6(a_1)) = Re(psi_6(a_2)) = -1/2.
# Consider the 1-variable CM theta series over a_0 vs a_1 in K = Q(sqrt(-3)):
#   Theta_j(z) = sum_{lambda in a_j} exp(-pi * |lambda|^2 / A_j + lambda * z)
# where A_j = sqrt(108)/2 = 3*sqrt(3).
# At a prime p === 1 (mod 3), the elliptic curve E_K has ORDINARY reduction mod p!
# What is the p-adic valuation of the n-th derivative of Theta_0(z) - Theta_1(z) at z=0?
# Wait: By Katz / Eisenstein-Hurwitz theory on CM elliptic curves:
#   - At INERT primes p === 2 (mod 3): D^p === 0 (mod p), so p | D^a Theta_j(0) for a >= p.
#     BUT at p === 2 (mod 3), Theta_0 and Theta_1 BOTH have the exact same p-adic divisibility (independent of psi_6!).
#   - At SPLIT primes p === 1 (mod 3): E_K is ORDINARY, so D^{p-1} === u_p != 0 (mod p) (Hasse invariant is a UNIT mod p!),
#     meaning NO forced p-adic divisibility occurs at p === 1 (mod 3)!
# Let's verify this directly on the algebraic derivatives of the equianharmonic Weierstrass p-function
#   (y^2 = 4x^3 - 4, CM by Z[omega], disc -3): p'' = 6 p^2!
# Compute the exact integer Laurent coefficients d_n of p(z) = 1/z^2 + sum_{k>=1} d_{6k-2} z^{6k-2} / (6k-2)!
# Wait: p'(z)^2 = 4 p(z)^3 - 4 => p''(z) = 6 p(z)^2, with c_4 = 0, c_6 = 1/7 (for g2=0, g3=4: p(z) = z^-2 + (1/7)*z^4 + ...).
# Better: use the Dixon / equianharmonic sm(z) with sm'(z) = cm(z)^2, cm'(z) = -sm(z)^2, sm(0)=0, cm(0)=1!
# sm(z)^3 + cm(z)^3 = 1 -> exact integer derivatives sm^(n)(0) for n = 3k+1!

N_dix = 40
sm = [sp.Integer(0)] * (N_dix + 1)
cm = [sp.Integer(0)] * (N_dix + 1)
cm[0] = sp.Integer(1)
fact = [sp.factorial(i) for i in range(N_dix + 1)]

for m in range(N_dix):
    # sm_{m+1} = (cm^2)_m = sum_{i+j=m} C(m,i) cm_i cm_j
    # cm_{m+1} = -(sm^2)_m = -sum_{i+j=m} C(m,i) sm_i sm_j
    s_cm2 = sum((fact[m] // (fact[i] * fact[m - i])) * cm[i] * cm[m - i] for i in range(m + 1))
    s_sm2 = sum((fact[m] // (fact[i] * fact[m - i])) * sm[i] * sm[m - i] for i in range(m + 1))
    sm[m + 1] = s_cm2
    cm[m + 1] = -s_sm2

print("Dixon elliptic function sm^(n)(0) (CM by Q(sqrt(-3))) — Inert (p=2 mod 3) vs Split (p=1 mod 3):")
for n in [7, 13, 19, 25, 31, 37]:
    val = abs(int(sm[n]))
    fac = sp.factorint(val)
    inert_p = {p: e for p, e in fac.items() if p % 3 == 2 and p <= n}
    split_p = {p: e for p, e in fac.items() if p % 3 == 1 and p <= n}
    missed_inert = [p for p in sp.primerange(5, n + 1) if p % 3 == 2 and val % p != 0]
    missed_split = [p for p in sp.primerange(7, n + 1) if p % 3 == 1 and val % p != 0]
    print(f"  n={n:2d}: inert p<=n dividing: {inert_p} (missed: {missed_inert})")
    print(f"        split p<=n dividing: {split_p} (missed: {missed_split})")
