import sympy as sp

print("=" * 76)
print("DIRECTION 2 CONSERVATION LAW: WHY OFF-CRITICAL SHIFT w > 0 CANNOT")
print("  BEAT THE A + B < 1 MOLLIFIER BARRIER")
print("=" * 76)

A, B, w, th_M = sp.symbols('A B w theta_M', real=True, positive=True)

# Suppose a mollified second-moment theorem on the critical line (w=0) has off-diagonal error:
#   E_off(w=0) = U^A * M^B
# (so at w=0, it beats U^1 whenever M < U^((1-A)/B), i.e., theta_max(0) = (1-A)/B).
# At off-critical denominator shift Re(1/2 + w), each dyadic block h, k ~ M gains M^{-2w}:
#   E_off(w) = U^A * M^{B - 2w} = U^{A + theta_M*(B - 2w)}.
# Meanwhile, from Entry 14 (even with our factor-of-2 cross-term breakthrough!), the tail error is:
#   E_tail(w) = U * M^{-2w} = U^{1 - 2*theta_M*w}.
# And from Entry 14 (shrunk Cauchy circle + Three-Lines), to prove Twin Primes + Goldbach we need BOTH
# errors to beat U^{1 - 2w}:
#   (1) Tail error < U^{1 - 2w}  <=>  1 - 2*theta_M*w < 1 - 2w  <=>  theta_M > 1
#   (2) Off-diag   < U^{1 - 2w}  <=>  A + theta_M*(B - 2w) < 1 - 2w

eq_crit = sp.simplify((A + 1 * (B - 2*w)) - (1 - 2*w))
print(f"At the minimum required length theta_M = 1:")
print(f"  (Off-diagonal exponent) - (Required target 1 - 2w) = {eq_crit}")
print(f"  Therefore, BOTH conditions hold simultaneously IF AND ONLY IF:  A + B < 1  (INDEPENDENT OF w!)")

print("\nTesting classical & state-of-the-art mollifier exponents (A, B):")
cases = [
    ("BCHB (1985) arbitrary coeffs (theta_max=1/2)", sp.Rational(0), sp.Rational(2)),
    ("BCHB / Conrey (1989) Kloosterman (theta_max=4/7, A=0)", sp.Rational(0), sp.Rational(7, 4)),
    ("BBLR (2017) Kloosterman (theta_max=4/7, A=1/2)", sp.Rational(1, 2), sp.Rational(7, 8)),
    ("Hypothetical Selberg lambda_1>=1/4 (theta_max=2/3, A=1/2)", sp.Rational(1, 2), sp.Rational(3, 4)),
    ("Hypothetical full M=U^1 cancellation (theta_max=1, A=1/2)", sp.Rational(1, 2), sp.Rational(1, 2)),
]
for name, a_val, b_val in cases:
    ab_sum = a_val + b_val
    th_max_0 = (1 - a_val) / b_val
    # At w = 1/4, max allowed theta_M to keep E_off(1/4) < U^(1/2):
    w_val = sp.Rational(1, 4)
    th_max_w = (1 - 2*w_val - a_val) / (b_val - 2*w_val) if (b_val - 2*w_val) > 0 else sp.oo
    print(f"  {name:58s}: A+B = {float(ab_sum):.3f} | th_max(w=0)={float(th_max_0):.3f} | th_max(w=1/4)={float(th_max_w) if th_max_w != sp.oo else 'inf'}")
