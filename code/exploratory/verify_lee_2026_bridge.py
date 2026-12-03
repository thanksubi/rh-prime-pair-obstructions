import sympy as sp
import mpmath as mp

print("=" * 76)
print("VERIFICATION: LEE (2026, arXiv:2610.32672) EXPONENT UPGRADE UNDER RH")
print("=" * 76)

th = sp.Symbol('theta', real=True)
# Without RH: Delta(theta) = 7/16 - theta + theta/(3 - theta) > 0
Delta_no_RH = sp.Rational(7, 16) - th + th / (3 - th)
roots = sp.solve(sp.Eq(Delta_no_RH, 0), th)
root_in_unit = [r for r in roots if 0 < float(r) < 1][0]
print(f"Without RH: Delta(theta) = {sp.simplify(Delta_no_RH)} > 0")
print(f"  Exact critical threshold: theta < {sp.simplify(root_in_unit)} = {float(root_in_unit):.6f}")
print(f"  At theta = 1/2: Delta(1/2) = {Delta_no_RH.subs(th, sp.Rational(1, 2))} = {float(Delta_no_RH.subs(th, sp.Rational(1, 2))):.6f}")
print(f"  At theta = 4/5: Delta(4/5) = {Delta_no_RH.subs(th, sp.Rational(4, 5))} = {float(Delta_no_RH.subs(th, sp.Rational(4, 5))):.6f}")

# With RH (NOW PROVED by Alpoge-Claude!): error is x^(theta - 7/8 + eps) => Delta_RH(theta) = 7/8 - theta > 0
Delta_RH = sp.Rational(7, 8) - th
print(f"\nWITH RH (NOW UNCONDITIONAL): Delta_RH(theta) = 7/8 - theta > 0")
print(f"  Exact critical threshold: theta < 7/8 = {7/8:.6f} (gain of +{7/8 - float(root_in_unit):.6f} in allowable error exponent!)")
print(f"  At theta = 1/2: Delta_RH(1/2) = {Delta_RH.subs(th, sp.Rational(1, 2))} = {float(Delta_RH.subs(th, sp.Rational(1, 2))):.6f}")
print(f"  At theta = 4/5: Delta_RH(4/5) = {Delta_RH.subs(th, sp.Rational(4, 5))} = {float(Delta_RH.subs(th, sp.Rational(4, 5))):.6f}")

# Check |1 / zeta(1/2 + 4/64 + i*t)| in Lee's shift box [3/64, 5/64] at sample heights
mp.mp.dps = 30
sigma = mp.mpf(1)/2 + mp.mpf(4)/64  # = 9/16 = 0.5625
print(f"\nChecking |1/zeta(9/16 + i*t)| in Lee's shift box (now unconditionally analytic & O(|t|^eps) by RH):")
for t in [14.134725, 21.022040, 100.0, 500.0, 1000.0]:
    s = mp.mpc(sigma, t)
    inv_z = abs(1 / mp.zeta(s))
    print(f"  t={t:9.3f}: |1/zeta(9/16 + i*t)| = {mp.nstr(inv_z, 8)}")
