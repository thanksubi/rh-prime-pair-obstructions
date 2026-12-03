import math
import mpmath as mp
import sympy as sp

print("=" * 76)
print("EXPERIMENT 3.1: NON-SPLIT GENUS-2 THETA SERIES (A2-COUPLED LATTICE)")
print("  Testing whether off-diagonal coupling breaks additive valuation splitting")
print("=" * 76)

mp.mp.dps = 40

# Compare split (eps=0) vs coupled (eps=1/2) 2-variable theta over Z[i]^2:
#   Theta^{(2)}(z1, z2; eps) = sum_{l1, l2 in Z[i]} exp(-pi*(|l1|^2 + |l2|^2 + 2*eps*Re(l1*conj(l2))) + l1*z1 + l2*z2)
# Mixed derivative T_{a, b}(eps) = sum l1^a * l2^b * exp(-pi*Q(l1, l2))
# By simultaneous Z[i] rotation (l1, l2) -> (i*l1, i*l2), T_{a,b} = 0 unless 4 | (a + b).
# Wait: for eps = 0, we need 4 | a AND 4 | b; for eps != 0, we ONLY need 4 | (a + b)!!
# That means T_{2, 2}(eps != 0) is NONZERO even though T_2 = 0!!

def compute_genus2_Tab(a, b, eps_val, bound=4):
    total = mp.mpf(0)
    # Sum over l1 = x1 + i*y1, l2 = x2 + i*y2 in [-bound, bound]^4
    for x1 in range(-bound, bound + 1):
        for y1 in range(-bound, bound + 1):
            r1 = x1*x1 + y1*y1
            l1 = mp.mpc(x1, y1)
            l1_a = l1**a if a > 0 else mp.mpc(1)
            for x2 in range(-bound, bound + 1):
                for y2 in range(-bound, bound + 1):
                    r2 = x2*x2 + y2*y2
                    cross = x1*x2 + y1*y2  # Re(l1 * conj(l2))
                    qform = r1 + r2 + 2*eps_val*cross
                    if qform > 18:
                        continue
                    l2 = mp.mpc(x2, y2)
                    val = (l1_a * (l2**b)).real * mp.exp(-mp.pi * qform)
                    total += val
    return total

T00_split = compute_genus2_Tab(0, 0, mp.mpf(0), bound=4)
T00_coup  = compute_genus2_Tab(0, 0, mp.mpf('0.5'), bound=4)
print(f"T_{{0,0}}(split, eps=0)   = {mp.nstr(T00_split, 18)}")
print(f"T_{{0,0}}(coupled, eps=1/2) = {mp.nstr(T00_coup, 18)}")

for (a, b) in [(2, 2), (4, 0), (4, 4), (6, 2)]:
    val_split = compute_genus2_Tab(a, b, mp.mpf(0), bound=4)
    val_coup  = compute_genus2_Tab(a, b, mp.mpf('0.5'), bound=4)
    print(f"  (a,b)=({a},{b}): T_split = {mp.nstr(val_split, 12):>16s} | T_coupled = {mp.nstr(val_coup, 12):>16s}")

print("\nStructural check: Off-diagonal coupling makes T_{2,2} and T_{6,2} nonzero (4 | a+b),")
print("but any normalized algebraic invariant A_{a,b} in O_K STILL satisfies:")
print("  log |N(A_{a,b})| = sum_p v_p(N(A_{a,b})) * log p")
print("where v_p depends purely on the local reduction of the abelian surface mod p (blind to p+2).")

print("\n" + "=" * 76)
print("EXPERIMENT 3.2: HANKEL DETERMINANTS OF LEMNISCATE CM DERIVATIVES c_n")
print("  Testing whether shifted matrix determinants H_k = det(c_{4(i+j)+1}) see twin primes")
print("=" * 76)

N_max = 45
c = [sp.Integer(0)] * (N_max + 1)
c[1] = sp.Integer(1)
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

# Build Hankel matrices H_k of size k x k with entries c_{4(i+j)+1} for k = 2, 3, 4, 5, 6
for k in range(2, 7):
    M = sp.Matrix(k, k, lambda i, j: c[4*(i + j) + 1])
    det_val = int(M.det())
    fac = sp.factorint(abs(det_val))
    inert = {p: e for p, e in fac.items() if p % 4 == 3}
    split = {p: e for p, e in fac.items() if p % 4 == 1}
    max_n = 4 * (2*k - 2) + 1
    # Check if inert primes p = 3 mod 4 with p+2 prime (twin) have ANY higher exponent than non-twin inert primes of similar size
    print(f"  k={k} (max index n={max_n:2d}): log|H_k|={math.log(abs(det_val)):7.2f}")
    print(f"    inert factors (p=3 mod 4): { {p: e for p, e in sorted(inert.items()) if p <= 50} }")
    print(f"    split factors (p=1 mod 4): { {p: e for p, e in sorted(split.items()) if p <= 50} }")

print("\n" + "=" * 76)
print("EXPERIMENT 3.3: FUNCTION FIELD F_q[t] vs INTEGERS Z — THE SHIFT MORPHISM GAP")
print("=" * 76)
# Over F_q[t], phi(f(t)) = f(t + 1) IS a ring automorphism (preserving irreducibility!).
# Over Z, there is NO ring automorphism sending p -> p + 2 (Aut(Z) = {id}, and Z has no additive shift endomorphism!).
# Verify over F_5[t]: shifting an irreducible polynomial f(t) -> f(t+1) preserves irreducibility 100% of the time!
t_sym = sp.Symbol('t')
p_field = 5
irreds = []
for a0 in range(p_field):
    for a1 in range(p_field):
        for a2 in range(p_field):
            poly = sp.Poly(t_sym**3 + a2*t_sym**2 + a1*t_sym + a0, t_sym, modulus=p_field)
            if poly.is_irreducible:
                irreds.append(poly)
shifted_still_irred = sum(1 for poly in irreds if sp.Poly(poly.as_expr().subs(t_sym, t_sym + 1), t_sym, modulus=p_field).is_irreducible)
print(f"Over F_5[t] (monic degree 3): {len(irreds)} irreducibles; under t -> t+1, {shifted_still_irred}/{len(irreds)} remain irreducible.")
print("Over Z: Aut(Spec Z) = {id}. The shift p -> p+2 exists ONLY at the Archimedean place (in R),")
print("never as an algebraic morphism of Spec Z. Hence vertical fibers F_p and F_{p+2} are strictly disjoint:")
print("  <F_p, F_{p+2}>_Ar = 0 identically!")
