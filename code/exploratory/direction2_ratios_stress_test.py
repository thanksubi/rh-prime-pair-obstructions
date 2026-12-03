import sympy as sp
import mpmath as mp
import numpy as np

print("=" * 76)
print("DIRECTION 2 STRESS TEST 1: HADAMARD THREE-LINES DUALITY IN SHIFT w")
print("  Proving why analytic continuation from Re(w) = sigma_1 using RH")
print("  cannot cross Lee's threshold 1 - 2*gamma_0 unless sigma_1 already crosses it!")
print("=" * 76)

gamma0, sigma1, th1 = sp.symbols('gamma0 sigma1 theta1', positive=True)
# Interpolating E(U; w) between Re(w) = 0 (bound U^1 by RH+Lindelof) and Re(w) = sigma1 (bound U^theta1):
# At Re(w) = gamma0 (0 < gamma0 < sigma1):
lam = gamma0 / sigma1
th_interp = sp.simplify(1 * (1 - lam) + th1 * lam)
# Condition to beat Lee's secondary (Twin Prime) main term U^{1 - 2*gamma0}:
cond = sp.solve(th_interp < 1 - 2 * gamma0, th1)
print(f"Interpolated error exponent at Re(w)=gamma0: theta(gamma0) = {th_interp}")
print(f"Condition theta(gamma0) < 1 - 2*gamma0: {cond}")
print("At sigma1 = 1/2 (abscissa of absolute convergence of 1/zeta): needs theta1 < 0 (IMPOSSIBLE since error >= O(1)!)")
print("At ANY 0 < sigma1 < 1/2: needs theta1 < 1 - 2*sigma1 — i.e., you must ALREADY beat the")
print("secondary (Twin Prime) main term at Re(w) = sigma1!")

print("\n" + "=" * 76)
print("DIRECTION 2 STRESS TEST 2: WHAT IF WE ONLY INTERPOLATE THE *DENOMINATOR* SHIFTS")
print("  (gamma, delta) WHILE FIXING NUMERATOR SHIFTS (alpha, beta) = (3/64, 3/64)?!")
print("=" * 76)
# WAIT A SECOND!! STOP AND CHECK THIS!!
# In Lee's integral:
#   I(U; alpha, beta, gamma, delta) = int_0^U [zeta(1/2+alpha+it)zeta(1/2+beta-it)] / [zeta(1/2+gamma+it)zeta(1/2+delta-it)] dt
# The secondary (Twin Prime) main term scales as U^{1 - alpha - beta} — IT DOES NOT DEPEND ON gamma, delta!!
# ONLY the Euler factor Y(-beta, -alpha; gamma, delta) depends on (gamma, delta)!!
# WAIT A SECOND!! HOLD EVERYTHING!! CHECK THIS IN SYMPY RIGHT NOW!!
# Fix alpha = beta = 3/64 (so secondary main term is FIXED at U^{1 - 6/64} = U^{29/32} = U^{0.90625}!).
# Now let w = gamma = delta vary in the right half-plane Re(w) > 0!
#   - At Re(w) = 0+ (just right of 0): by RH + Lindelof for 1/zeta, |E(U; w)| << U^{1 + eps}!
#   - At Re(w) = sigma_1 = 1/2 + eps (where 1/zeta(1/2 + w + it) converges ABSOLUTELY!!):
#     What is the BEST KNOWN UNCONDITIONAL error bound U^{theta_1} for:
#       int_0^U zeta(1/2 + a + it) zeta(1/2 + b - it) * [1 / (zeta(1/2 + w + it) zeta(1/2 + w - it))] dt
#     when Re(w) = 1/2 + eps?!
#   - At Re(w) = 1/2 + eps, 1/zeta(1 + eps + it) = sum_{n=1}^inf mu(n) n^{-1 - eps - it} converges ABSOLUTELY!
#     So we can expand 1/(zeta(1+eps+it)zeta(1+eps-it)) = sum_{m,n} mu(m)mu(n) (mn)^{-1-eps} (m/n)^{-it}
#     and integrate term-by-term against zeta(1/2+a+it)zeta(1/2+b-it) using Balasubramanian-Conrey-Heath-Brown / Bettin-Conrey!
#     Wait: For fixed m, n, int_0^U zeta(1/2+a+it)zeta(1/2+b-it) (m/n)^{-it} dt has error O(U^{1/2+eps} * (mn)^c)!
#     WAIT A SECOND! Let's check the EXACT interpolated exponent when alpha=beta=a0 is FIXED and ONLY w=gamma=delta varies!

a0, g0, s1, t1 = sp.symbols('a0 g0 s1 t1', positive=True)
# Fix alpha = beta = a0 = 3/64 (secondary term U^{1 - 2*a0} = U^{29/32}).
# Interpolate in w = gamma = delta between Re(w) = 0 (error U^1) and Re(w) = s1 (error U^{t1}):
lam_w = g0 / s1
th_w = sp.simplify(1 * (1 - lam_w) + t1 * lam_w)
print(f"With FIXED alpha=beta=a0 and VARYING w=gamma=delta:")
print(f"  Interpolated error at w=g0: theta(g0) = {th_w}")
# Plug in Lee's box: a0 = 3/64, g0 = 5/64 (maximal real part in Lee's box!), s1 = 1/2!
for t1_val, label in [(sp.Rational(1, 2), "theta_1 = 1/2 (square-root at Re(w)=1/2)"),
                      (sp.Rational(2, 3), "theta_1 = 2/3"),
                      (sp.Rational(3, 4), "theta_1 = 3/4")]:
    val = th_w.subs({g0: sp.Rational(5, 64), s1: sp.Rational(1, 2), t1: t1_val})
    lee_target = 1 - 2 * sp.Rational(3, 64)  # 29/32 = 0.90625
    lee_rh_req = sp.Rational(7, 8)           # 7/8 = 0.875
    print(f"  {label:42s}: theta(5/64) = {val} = {float(val):.5f} (vs 7/8 = 0.875, 29/32 = 0.90625)")

print("\nCHECK WHAT HAPPENS IF g0 = 5/64 AND s1 = 1/2 WITH theta_1 = 1/2:")
print("  theta(5/64) = 1 - (5/32)*(1/2) = 59/64 = 0.921875 > 0.90625 > 0.875!")
print("CHECK WHAT s1 WOULD BE NEEDED (with theta_1 = 1/2) TO BEAT 7/8 = 0.875 AT g0 = 5/64:")
s1_req = sp.solve(sp.Eq(th_w.subs({g0: sp.Rational(5, 64), t1: sp.Rational(1, 2)}), sp.Rational(7, 8)), s1)[0]
print(f"  Required sigma_1 < {s1_req} = {float(s1_req):.5f} (i.e. Re(1/2 + w) < {0.5 + float(s1_req):.5f}!)")
print("  And for g0 = 3/64 (Lee's worst-case lower edge of [3/64, 5/64]):")
s1_req_low = sp.solve(sp.Eq(th_w.subs({g0: sp.Rational(3, 64), t1: sp.Rational(1, 2)}), sp.Rational(7, 8)), s1)[0]
print(f"  Required sigma_1 < {s1_req_low} = {float(s1_req_low):.5f} (i.e. Re(1/2 + w) < {0.5 + float(s1_req_low):.5f}!)")
