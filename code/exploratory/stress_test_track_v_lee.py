import math
import sympy as sp
import mpmath as mp
import numpy as np

print("=" * 76)
print("TRACK V ADVERSARIAL STRESS TEST 1: SYMBOLIC SCALING-INVARIANCE WALL")
print("  Why naive RH truncation of 1/zeta hits M > U^2 for ALL gamma_0 > 0")
print("=" * 76)

U, gamma0, theta_M = sp.symbols('U gamma0 theta_M', positive=True)
# Secondary (Twin Prime) main term in Lee's Hypothesis 2.1:
#   int_0^U (t / 2pi)^{-alpha - beta} dt ~ U^{1 - 2*gamma0}  (for Re(alpha)=Re(beta)=gamma0)
exp_secondary = 1 - 2 * gamma0

# Truncating 1/zeta(1/2 + gamma0 + it) at length M = U^{theta_M} under RH (Lindelof for 1/zeta):
#   |1/zeta - D_M| << U^eps * M^{-gamma0} = U^{-theta_M * gamma0 + eps}
# Integrating over [0, U] gives error U^{1 - theta_M * gamma0 + eps}.
exp_trunc_err = 1 - theta_M * gamma0

# Condition for truncation error to beat the secondary (Twin Prime) main term:
ineq = sp.solve(exp_trunc_err < exp_secondary, theta_M)
print(f"Secondary (Twin Prime) main term exponent: 1 - 2*gamma0")
print(f"RH truncation error exponent (M = U^theta_M): 1 - theta_M * gamma0")
print(f"Condition for truncation error < secondary main term: {ineq}")
print(f"At Lee's shift box center gamma0 = 4/64 = 1/16:")
print(f"  Secondary main term = U^{float(exp_secondary.subs(gamma0, sp.Rational(1,16))):.5f} = U^(7/8)")
print(f"  With BCHB/Conrey mollifier ceiling M = U^(4/7): error = U^{float(exp_trunc_err.subs({gamma0: sp.Rational(1,16), theta_M: sp.Rational(4,7)})):.5f} = U^(27/28)")
print(f"  With Mean-Value-Theorem ceiling    M = U^1    : error = U^{float(exp_trunc_err.subs({gamma0: sp.Rational(1,16), theta_M: 1})):.5f} = U^(15/16)")
print(f"  Required to reach U^(7/8)                     : M > U^2 (INDEPENDENT of gamma0!)")

print("\n" + "=" * 76)
print("TRACK V ADVERSARIAL STRESS TEST 2: NUMERICAL 2-OVER-2 ZETA RATIO INTEGRAL")
print("  Computing exact I(U) vs Main Term 1 + Secondary Term 2 vs Truncated D_M")
print("=" * 76)

mp.mp.dps = 25

# Pick real shifts inside Lee's exact box [3/64, 5/64]:
# alpha = beta = 3/64, gamma = delta = 5/64 (so alpha+beta = 6/64 = 3/32, gamma+delta = 10/64 = 5/32)
a = mp.mpf(3)/64
b = mp.mpf(3)/64
g = mp.mpf(5)/64
d = mp.mpf(5)/64

# Compute Euler product A(alpha, beta; gamma, delta)
def compute_A(al, be, ga, de, P_max=5000):
    prod = mp.mpf(1)
    for p in sp.primerange(2, P_max):
        pf = mp.mpf(p)
        num = (1 - pf**(-1 - ga - de)) * (1 - pf**(-1 - be - ga) - pf**(-1 - al - de) + pf**(-1 - ga - de))
        den = (1 - pf**(-1 - be - ga)) * (1 - pf**(-1 - al - de))
        prod *= num / den
    return prod

def compute_Y(al, be, ga, de):
    A_val = compute_A(al, be, ga, de)
    z_fac = (mp.zeta(1 + al + be) * mp.zeta(1 + ga + de)) / (mp.zeta(1 + al + de) * mp.zeta(1 + be + ga))
    return z_fac * A_val

Y1 = compute_Y(a, b, g, d)
Y2 = compute_Y(-b, -a, g, d)
print(f"Shifts: alpha=beta=3/64={float(a):.5f}, gamma=delta=5/64={float(g):.5f}")
print(f"  Y(a, b; g, d)   = {mp.nstr(Y1, 10)}")
print(f"  Y(-b, -a; g, d) = {mp.nstr(Y2, 10)}")

# Numerically integrate I(U) = int_1^U |zeta(1/2+a+it) / zeta(1/2+g+it)|^2 dt
# (starting at t=1 to avoid the pole at t=0 of zeta(1/2+a+it)? Wait: at t=0, 1/2+a = 35/64 != 1, so NO pole at t=0!)
# Use trapezoidal/midpoint rule with fine grid dt=0.05 (very smooth for real shifts > 0!)
U_max = 100
dt = 0.05
ts = np.arange(0.0, U_max + dt/2, dt)
vals_exact = np.zeros(len(ts), dtype=np.float64)
inv_zeta_vals = np.zeros(len(ts), dtype=np.complex128)
zeta_num_vals = np.zeros(len(ts), dtype=np.complex128)

for idx, t in enumerate(ts):
    s_num = mp.mpc(mp.mpf('0.5') + a, t)
    s_den = mp.mpc(mp.mpf('0.5') + g, t)
    zn = complex(mp.zeta(s_num))
    zd = complex(mp.zeta(s_den))
    zeta_num_vals[idx] = zn
    inv_zeta_vals[idx] = 1.0 / zd
    vals_exact[idx] = abs(zn / zd)**2

# Precompute Mobius mu(n) up to M_max = 400
M_max = 400
mu = np.array([0] + [int(sp.mobius(n)) for n in range(1, M_max + 1)], dtype=np.float64)
ns = np.arange(1, M_max + 1, dtype=np.float64)

def trunc_integral(U_val, M_val):
    mask = ts <= U_val + 1e-9
    t_sub = ts[mask]
    zn_sub = zeta_num_vals[mask]
    # D_M(1/2 + g + it) = sum_{n=1}^{M_max} mu(n) * exp(-n/M_val) * n^{-(1/2 + g + it)}
    w = mu[1:] * np.exp(-ns / M_val) * (ns ** (-(0.5 + float(g))))
    # phase matrix: exp(-i * t * log(n))
    log_n = np.log(ns)
    # compute in chunks to stay fast
    D_M = np.exp(-1j * np.outer(t_sub, log_n)) @ w
    integrand = np.abs(zn_sub * D_M)**2
    return float(np.trapezoid(integrand, t_sub))

for U_val in [25, 50, 100]:
    mask = ts <= U_val + 1e-9
    I_exact = float(np.trapezoid(vals_exact[mask], ts[mask]))
    term1 = float(U_val * Y1)
    # int_0^U (t/(2pi))^{-(a+b)} dt = (2pi)^{a+b} * U^{1-a-b} / (1-a-b)
    ab = float(a + b)
    term2 = float(Y2) * ((2 * math.pi)**ab) * (U_val**(1 - ab)) / (1 - ab)
    pred = term1 + term2
    err_ratios = I_exact - pred
    print(f"\nU = {U_val:3d}:")
    print(f"  Exact I(U)            = {I_exact:10.4f}")
    print(f"  Main term 1 (U*Y1)    = {term1:10.4f}")
    print(f"  Secondary term 2 (TP) = {term2:+10.4f}  (scales as U^{1-ab:.4f})")
    print(f"  Ratios pred (T1 + T2) = {pred:10.4f}  |  Actual error = {err_ratios:+8.4f} (|err|/U^0.5 = {abs(err_ratios)/math.sqrt(U_val):.3f})")
    for theta_test in [0.5, 0.75, 1.0]:
        M_val = max(2.0, U_val ** theta_test)
        if M_val <= M_max / 3:
            I_trunc = trunc_integral(U_val, M_val)
            trunc_diff = I_trunc - I_exact
            print(f"  Truncated D_M (M=U^{theta_test:.2f}={M_val:5.1f}): I_trunc={I_trunc:10.4f}, trunc_err={trunc_diff:+8.4f} (vs |T2|={abs(term2):.2f})")
