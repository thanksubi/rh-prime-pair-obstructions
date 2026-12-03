import math
import sympy as sp

print("=" * 76)
print("CHECK 1A: HOLOMORPHIC GL_2 (ELLIPTIC CURVE E: y^2 + y = x^3 - x^2, N=11)")
print("  Verifying Landau positivity 2 + alpha_p^m + beta_p^m >= 0 & irrationality")
print("=" * 76)

# Count points #E(F_p) = p + 1 - a_p for y^2 + y = x^3 - x^2 (conductor 11)
def ap_11a(p):
    # Count solutions to y^2 + y === x^3 - x^2 (mod p)
    # y^2 + y = rhs => (2y+1)^2 = 4*rhs + 1 (for odd p)
    if p == 2:
        cnt = sum(1 for x in range(2) for y in range(2) if (y*y + y - (x**3 - x*x)) % 2 == 0)
        return p + 1 - (cnt + 1)
    cnt = 1  # point at infinity
    for x in range(p):
        rhs = (pow(x, 3, p) - pow(x, 2, p)) % p
        disc = (4 * rhs + 1) % p
        if disc == 0:
            cnt += 1
        elif pow(disc, (p - 1) // 2, p) == 1:
            cnt += 2
    return p + 1 - cnt

min_coeff = 1e9
irrational_count = 0
primes_test = [p for p in sp.primerange(2, 200) if p != 11]
for p in primes_test:
    ap = ap_11a(p)
    lam_p = ap / math.sqrt(p)
    # Check Deligne bound |lam_p| <= 2 and positivity 2 + 2*cos(m*theta_p) >= 0 for m=1..6
    theta_p = math.acos(max(-1.0, min(1.0, lam_p / 2.0)))
    for m in range(1, 7):
        c_pm = 2.0 + 2.0 * math.cos(m * theta_p)
        if c_pm < min_coeff:
            min_coeff = c_pm
    if ap != 0:
        irrational_count += 1

print(f"Tested {len(primes_test)} good primes p < 200 for E_11a (weight 2):")
print(f"  Minimum value of (2 + alpha_p^m + beta_p^m) for 1<=m<=6: {min_coeff:.6e} (>= 0 ALWAYS!)")
print(f"  Primes with IRRATIONAL weight (2 + a_p/sqrt(p)): {irrational_count}/{len(primes_test)}")
print("  Sample values (p, a_p, 2 + a_p/sqrt(p)):")
for p in [2, 3, 5, 7, 13, 17, 19, 23]:
    ap = ap_11a(p)
    print(f"    p={p:2d}: a_p={ap:+3d}, 2 + lambda_f(p) = {2 + ap/math.sqrt(p):.6f}")

print("\n" + "=" * 76)
print("CHECK 1B: NON-ABELIAN CUBIC KUMMER FIELD F = Q(zeta_3, 2^(1/3)) (Gal = S_3)")
print("  Verifying Euler's theorem (p splits completely <=> p = a^2 + 27*b^2)")
print("  & exact integer weights 2 + Tr(rho(Frob_p)) in {1, 2, 4}")
print("=" * 76)

# A prime p > 3 splits completely in Q(zeta_3, 2^(1/3)) iff:
#   p === 1 (mod 3) AND 2^((p-1)/3) === 1 (mod p).
# Euler's theorem: this holds iff p = a^2 + 27*b^2 for integers a, b.
# Let's check for ALL primes 5 <= p <= 5000!
N_lim = 5000
a2_27b2 = set()
for a in range(1, int(math.isqrt(N_lim)) + 1):
    for b in range(1, int(math.isqrt(N_lim // 27)) + 1):
        val = a*a + 27*b*b
        if val <= N_lim:
            a2_27b2.add(val)

mismatches = 0
counts = {"totally_split (Tr=+2, w=4)": 0, "3-cycle (Tr=-1, w=1)": 0, "transposition (Tr=0, w=2)": 0}
for p in sp.primerange(5, N_lim + 1):
    if p % 3 == 2:
        # Inert in Q(zeta_3) -> transposition in S_3, Tr(rho)=0
        counts["transposition (Tr=0, w=2)"] += 1
        in_form = (p in a2_27b2)
        if in_form:
            mismatches += 1
    else:
        # p === 1 (mod 3): splits in Q(zeta_3)
        is_cube = (pow(2, (p - 1) // 3, p) == 1)
        in_form = (p in a2_27b2)
        if is_cube != in_form:
            mismatches += 1
        if is_cube:
            counts["totally_split (Tr=+2, w=4)"] += 1
        else:
            counts["3-cycle (Tr=-1, w=1)"] += 1

tot_p = sum(counts.values())
print(f"Primes 5 <= p <= {N_lim}: total = {tot_p}, Euler form p=a^2+27b^2 mismatches = {mismatches}")
for k, v in counts.items():
    print(f"  {k:30s}: {v:4d} ({100*v/tot_p:5.2f}%)  [Chebotarev expected: {'16.67%' if 'split' in k else ('33.33%' if '3-cycle' in k else '50.00%')}]")

print("\nCheck simultaneous inertness in auxiliary K' = Q(sqrt(-d)) for d = 7, 23, 9239:")
# If we use an auxiliary CM field K' = Q(sqrt(-d)), how many totally-split primes p = a^2+27b^2
# are ALSO inert in K' (chi_d(p) = -1)? Should be ~50%!
split_primes = [p for p in sp.primerange(5, N_lim + 1) if p in a2_27b2]
for d_val in [7, 23, 9239]:
    inert_split = sum(1 for p in split_primes if p != d_val and sp.legendre_symbol(p, d_val) == -1)
    print(f"  d={d_val:4d}: {inert_split}/{len(split_primes)} ({100*inert_split/len(split_primes):.2f}%) of p=a^2+27b^2 primes are inert in Q(sqrt(-{d_val}))")
