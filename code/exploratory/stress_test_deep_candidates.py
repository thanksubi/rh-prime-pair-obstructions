import math
import numpy as np
import sympy as sp

print("=" * 76)
print("DEEP CANDIDATE BETA: SHORT-INTERVAL VARIANCE (h=3) <-> TWIN PRIMES")
print("AND ADVERSARIAL SIGNAL-TO-NOISE CHECK")
print("=" * 76)

X_max = 200_000
lam = np.zeros(X_max + 5, dtype=np.float64)
for p in sp.primerange(2, X_max + 5):
    lp = math.log(p)
    pk = p
    while pk <= X_max + 4:
        lam[pk] = lp
        pk *= p

# For h = 3: S_3(n) = Lambda(n+1) + Lambda(n+2) + Lambda(n+3)
# Expanding S_3(n)^2:
#   Lambda(n+1)^2 + Lambda(n+2)^2 + Lambda(n+3)^2
#   + 2*Lambda(n+1)*Lambda(n+2) + 2*Lambda(n+2)*Lambda(n+3)
#   + 2*Lambda(n+1)*Lambda(n+3)
# Note: Lambda(m)*Lambda(m+1) is nonzero ONLY when {m, m+1} are both prime powers (e.g. (2,3), (3,4), (4,5), (7,8), (8,9), (15,16) no, (16,17), (31,32), ... - powers of 2 adjacent to Fermat/Mersenne primes, total O(log^2 X)!)
S3 = lam[1:X_max+1] + lam[2:X_max+2] + lam[3:X_max+3]
cum_S3_sq = np.cumsum(S3**2)
cum_diag = np.cumsum(lam[1:X_max+1]**2 + lam[2:X_max+2]**2 + lam[3:X_max+3]**2)
cum_adj1 = np.cumsum(2 * lam[1:X_max+1] * lam[2:X_max+2] + 2 * lam[2:X_max+2] * lam[3:X_max+3])
cum_twin = np.cumsum(2 * lam[1:X_max+1] * lam[3:X_max+3])  # 2 * psi_2(X)

for X in [1000, 10000, 50000, 100000, 200000]:
    lhs = cum_S3_sq[X-1]
    diag = cum_diag[X-1]
    adj1 = cum_adj1[X-1]
    twin2 = cum_twin[X-1]
    diff = lhs - diag - adj1
    snr = twin2 / diag
    print(f"X={X:6d}: sum S_3^2 = {lhs:11.1f}, diag = {diag:11.1f}, adj1(d=1) = {adj1:6.1f}, 2*psi_2 = {twin2:9.1f} (check err={abs(diff-twin2):.2e}), SNR = {snr:.4f}")

print("\nAdversarial check on variance precision required:")
print("  Diagonal grows as 3 * X * log(X), while 2 * psi_2(X) grows as 4 * C_2 * X ~ 2.64 * X.")
print("  Thus SNR ~ (4*C_2 / 3) / log(X) -> 0 as X -> infinity!")
print("  To isolate 2*psi_2(X) > 0 from the h=3 variance, one needs error o(X) in the variance,")
print("  which is strictly stronger than RH (equivalent to Pair Correlation at T ~ X).")

print("\n" + "=" * 76)
print("ADVERSARIAL CHECK: GENERALIZED PAIR-CORRELATION / ZERO-CANCELLATION")
print("=" * 76)
# Suppose we have a prime-counting error bound |psi(x; q, a) - x/phi(q)| <= C * sqrt(x) * log^2(q*x) (GRH).
# Compute the trivial GRH sum over q <= Q: sum_{q <= Q} sqrt(x) * log^2(q*x) ~ Q * sqrt(x) * log^2(x).
# For this to be o(x / log^A(x)), we need Q = o(sqrt(x) / log^{A+2}(x)) => theta = 1/2!
x_sym, theta_sym = sp.symbols('x theta', positive=True)
grh_sum_exp = theta_sym + sp.Rational(1, 2)
eh_target_exp = 1
theta_crit = sp.solve(sp.Eq(grh_sum_exp, eh_target_exp), theta_sym)[0]
print(f"Pointwise GRH summed over q <= x^theta gives x^(theta + 1/2), which meets main term x^1 at theta = {theta_crit}.")
print("Conclusion: No zero-free-region proof (even full GRH) can exceed theta = 1/2 without")
print("cross-modulus cancellation among critical-line zeros (dispersion / Kloosterman / GL_2 spectral theory).")
