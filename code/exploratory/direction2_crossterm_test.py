import math
import numpy as np
import mpmath as mp
import sympy as sp

print("=" * 76)
print("DIRECTION 2 DEEP PUSH: TESTING THE QUADRATIC TAIL |R_M|^2 vs")
print("  THE OSCILLATORY CROSS-TERM 2*Re(conj(D_M)*R_M) AT Re(1/2 + w) = 3/4!")
print("=" * 76)

mp.mp.dps = 20

# Fix numerator shifts alpha = beta = 1/16 (0.0625), denominator shift w = 1/4 (so 1/2 + w = 3/4 = 0.75)
a = 0.0625
w = 0.25
sigma_num = 0.5 + a   # 0.5625
sigma_den = 0.5 + w   # 0.75

U = 120.0
dt = 0.05
ts = np.arange(0.0, U + dt/2, dt)

zeta_num = np.zeros(len(ts), dtype=np.complex128)
inv_zeta_den = np.zeros(len(ts), dtype=np.complex128)
for idx, t in enumerate(ts):
    zeta_num[idx] = complex(mp.zeta(mp.mpc(sigma_num, t)))
    inv_zeta_den[idx] = 1.0 / complex(mp.zeta(mp.mpc(sigma_den, t)))

abs_zn2 = np.abs(zeta_num)**2
I_exact = float(np.trapezoid(abs_zn2 * (np.abs(inv_zeta_den)**2), ts))

# Precompute Mobius mu(n) up to M_max = 600
M_max = 600
mu = np.array([int(sp.mobius(n)) for n in range(1, M_max + 1)], dtype=np.float64)
ns = np.arange(1, M_max + 1, dtype=np.float64)
log_n = np.log(ns)
phase_mat = np.exp(-1j * np.outer(ts, log_n))

print(f"At U = {U}, Re(num) = {sigma_num}, Re(den) = {sigma_den}, Exact I(U) = {I_exact:.4f}\n")
print(f"{'M':>5s} | {'I_exact - I_DM':>14s} | {'Cross 2Re(DM*RM)':>16s} | {'Quad |RM|^2':>12s} | {'Cross*M^0.25':>12s} | {'Quad*M^0.50':>11s}")
print("-" * 82)

# Use SHARP cutoff D_M = sum_{n <= M} mu(n) n^{-3/4 - it} (so n <= M and k > M are strictly disjoint!)
# AND also compare smooth cutoff exp(-n/M)!
for M in [5, 10, 20, 40, 80, 120, 200]:
    # Sharp cutoff
    w_vec = np.zeros(M_max, dtype=np.float64)
    w_vec[:M] = mu[:M] * (ns[:M] ** (-sigma_den))
    D_M = phase_mat @ w_vec
    R_M = inv_zeta_den - D_M
    I_DM = float(np.trapezoid(abs_zn2 * (np.abs(D_M)**2), ts))
    I_cross = float(np.trapezoid(abs_zn2 * (2.0 * np.real(np.conj(D_M) * R_M)), ts))
    I_quad = float(np.trapezoid(abs_zn2 * (np.abs(R_M)**2), ts))
    tot_diff = I_exact - I_DM
    # Verify tot_diff == I_cross + I_quad
    assert abs(tot_diff - (I_cross + I_quad)) < 1e-6
    print(f"{M:5d} | {tot_diff:+14.4f} | {I_cross:+16.4f} | {I_quad:12.4f} | {I_cross*(M**0.25):+12.4f} | {I_quad*(M**0.50):11.4f}")

print("\nNow repeat with SMOOTH cutoff exp(-n/M):")
print(f"{'M':>5s} | {'I_exact - I_DM':>14s} | {'Cross 2Re(DM*RM)':>16s} | {'Quad |RM|^2':>12s} | {'Cross*M^0.25':>12s} | {'Quad*M^0.50':>11s}")
print("-" * 82)
for M in [5, 10, 20, 40, 80, 120]:
    w_vec = mu * np.exp(-ns / M) * (ns ** (-sigma_den))
    D_M = phase_mat @ w_vec
    R_M = inv_zeta_den - D_M
    I_DM = float(np.trapezoid(abs_zn2 * (np.abs(D_M)**2), ts))
    I_cross = float(np.trapezoid(abs_zn2 * (2.0 * np.real(np.conj(D_M) * R_M)), ts))
    I_quad = float(np.trapezoid(abs_zn2 * (np.abs(R_M)**2), ts))
    tot_diff = I_exact - I_DM
    print(f"{M:5d} | {tot_diff:+14.4f} | {I_cross:+16.4f} | {I_quad:12.4f} | {I_cross*(M**0.25):+12.4f} | {I_quad*(M**0.50):11.4f}")

print("\n" + "=" * 76)
print("SYMBOLIC CHECK OF THE DIAGONAL OF THE CROSS-TERM 2*Re(conj(D_M)*R_M)*|zeta|^2")
print("=" * 76)
# Compute the EXACT diagonal contribution of:
#   sum_{n <= M} sum_{k > M} mu(n) mu(k) / (n k)^{3/4} * sum_{m1*n = m2*k} 1 / (m1 m2)^{1/2 + a}
# Let g = gcd(n, k), n = g*n', k = g*k' with gcd(n', k') = 1.
# Then m1*n' = m2*k' => m1 = r*k', m2 = r*n'.
# So sum_{m1*n = m2*k} (m1*m2)^{-(1/2+a)} = (n'*k')^{-(1/2+a)} * zeta(1 + 2a)!
# Therefore, the diagonal of the cross-term is:
#   2 * U * zeta(1 + 2a) * sum_{n <= M < k} mu(n)*mu(k) * gcd(n,k)^{1 + 2a} / (n*k)^{5/4 + a}
# Look at the k-sum for fixed n <= M:
#   sum_{k > M} mu(k) * gcd(n,k)^{1+2a} / k^{5/4 + a} !!
# WAIT A SECOND!! STOP EVERYTHING!!
# The k-sum is sum_{k > M} mu(k) / k^{5/4 + a} — ITS EXPONENT IS 5/4 + a > 1 (IT CONVERGES ABSOLUTELY!),
# AND ITS SIZE IS O(M^{-(1/4 + a)}) — WAIT: UNDER RH, sum_{k > M} mu(k) / k^{5/4 + a} IS
# EVEN SMALLER: BY PARTIAL SUMMATION WITH M(x) = O(x^{1/2+eps}), IT IS O(M^{-(3/4 + a) + eps})!!
print("WAIT A SECOND! Check the exact diagonal of Cross = 2*Re(conj(D_M)*R_M) * |zeta(1/2+a+it)|^2:")
print("  Exponent of k in diagonal sum: 1/2 + w + (1/2 + a) = 1 + w + a = 5/4 + a!")
print("  Under RH (M(x) = sum_{k<=x} mu(k) = O(x^{1/2+eps})), partial summation gives:")
print("    sum_{k > M} mu(k) / k^{1 + w + a} = O(M^{1/2 - (1 + w + a) + eps}) = O(M^{-(1/2 + w + a) + eps})!")
print("  At w = 1/4, a = 1/16: 1/2 + w + a = 13/16 = 0.8125 >> 0.25!!")
