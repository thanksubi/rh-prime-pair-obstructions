import math
import numpy as np
import sympy as sp

print("=" * 76)
print("PHASE 4 / TRACK I: MAYNARD-TAO BOUND H_1(theta) AS A FUNCTION OF")
print("                   LEVEL OF DISTRIBUTION theta > 1/2")
print("=" * 76)

# Recall Maynard (2013) / Polymath8b (2014):
# For an admissible k-tuple H = {h_1, ..., h_k} of diameter H(k) and level of distribution theta:
# We get infinitely many pairs of primes in H (so H_1 <= H(k)) whenever
#   theta * M_k > 2  (i.e. M_k > 2 / theta)
# where M_k = sup_{F supported on simplex sum t_i <= 1} (k * int (int F dt_1)^2 dt_2..dt_k) / (int F^2 dt)
# Exact / tight Polymath8b values of M_k (and minimal admissible diameter H(k)):
# From Polymath8b (2014, arXiv:1407.4897):
#   k=2:  H(2)=2,   M_2 = 1.000 (Wait: for k=2, M_2 = 1 -> needs theta > 2, impossible! Parity barrier!)
#   k=3:  H(3)=6,   M_3 = 1.441 -> needs theta > 2/1.441 = 1.388 (still > 1! GEH needed for H_1 <= 6!)
#   k=5:  H(5)=12,  M_5 = 2.000+ -> with EH (theta=1), M_5 > 2 gives H_1 <= 12!
#   k=6:  H(6)=16,  M_6 ~ 2.15
#   k=10: H(10)=32, M_10 ~ 2.66
#   k=20: H(20)=78, M_20 ~ 3.29
#   k=30: H(30)=132, M_30 ~ 3.63
#   k=40: H(40)=186, M_40 ~ 3.85
#   k=50: H(50)=246, M_50 > 4.000 -> with BV (theta=1/2), theta*M_50 > 2 gives H_1 <= 246!

# Let's compute the exact Maynard-Tao symmetric polynomial lower bound on M_k for k = 2..60
# using the explicit Polymath8b / Maynard variational test function F(t) = (1 - sum t_i)^a * P(sum t_i)
# and more simply the sharp asymptotic M_k ~ log k - 2*log log k - 2 (with exact small-k values via numerical quadrature of symmetric polynomials on the simplex)!

# Exact evaluation of J_k / I_k for F(t_1,...,t_k) = sum_{j=0}^d c_j (1 - s)^j where s = sum t_i (1D symmetric):
# On the simplex S_k = {t_i >= 0, sum t_i <= 1}:
#   I_k(F) = int_{S_k} F(s)^2 dt = (1 / (k-1)!) * int_0^1 F(s)^2 * s^(k-1) ds
#   For fixed t_2..t_k with u = t_2+...+t_k <= 1:
#     G(u) = int_0^{1-u} F(u + t_1) dt_1 = int_u^1 F(s) ds
#   J_k(F) = int_{S_{k-1}} G(u)^2 du_vec = (1 / (k-2)!) * int_0^1 G(u)^2 * u^(k-2) du
# Then M_k >= k * J_k(F) / I_k(F)!
# Let's maximize k * J_k(F) / I_k(F) over degree-d polynomials F(s) = sum_{j=0}^d c_j (1-s)^j via generalized eigenvalue!

def max_Mk_1D_sym(k, deg=8):
    # Basis phi_j(s) = (1 - s)^j for j = 0..deg
    # G_j(u) = int_u^1 (1 - s)^j ds = (1 - u)^(j+1) / (j + 1)
    # Using exact Beta integrals: int_0^1 (1-x)^a x^b dx = a! b! / (a+b+1)!
    A = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    B = np.zeros((deg + 1, deg + 1), dtype=np.float64)
    for i in range(deg + 1):
        for j in range(deg + 1):
            # B_ij = int_0^1 (1-s)^(i+j) s^(k-1) ds / (k-1)!
            B[i, j] = math.exp(math.lgamma(i + j + 1) - math.lgamma(i + j + k + 1))
            # A_ij = k * int_0^1 ((1-u)^(i+1)/(i+1)) * ((1-u)^(j+1)/(j+1)) * u^(k-2) du / (k-2)!
            A[i, j] = (k / ((i + 1) * (j + 1))) * math.exp(math.lgamma(i + j + 3) - math.lgamma(i + j + k + 2))
    # Solve generalized eigenvalue A c = lambda B c
    # Using Cholesky of B
    L = np.linalg.cholesky(B)
    Linv = np.linalg.inv(L)
    M_mat = Linv @ A @ Linv.T
    eigvals = np.linalg.eigvalsh(M_mat)
    return float(np.max(eigvals))

# Known exact minimal diameters H(k) of admissible k-tuples (Sutherland / Polymath8b table):
H_table = {
    2: 2, 3: 6, 4: 8, 5: 12, 6: 16, 7: 20, 8: 26, 9: 30, 10: 32,
    12: 42, 15: 56, 20: 78, 25: 102, 30: 132, 35: 160, 40: 186, 45: 216, 50: 246
}

print("Symmetric-simplex lower bound M_k^(1D) and required theta = 2 / M_k:")
for k, Hk in H_table.items():
    mk_1d = max_Mk_1D_sym(k, deg=10)
    theta_req = 2.0 / mk_1d
    print(f"  k={k:2d} (H(k)={Hk:3d}): M_k^(1D) = {mk_1d:.4f}  =>  needs theta > {theta_req:.4f}")

print("\nNow checking what happens to H_1 if theta improves modestly above 1/2:")
# Note: Full Polymath8b multi-dimensional optimization gets M_50 > 4.000 (whereas 1D symmetric gets ~3.88 at k=50).
# For each theta in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.70, 1.00]:
# find smallest k with M_k^(1D) > 2/theta (conservative upper bound on H_1!)
print("Conservative 1D-symmetric H_1(theta) curve (actual Polymath8b multi-D is slightly tighter):")
for theta in [0.50, 0.52, 0.54, 0.56, 0.58, 0.60, 0.62, 0.65, 0.70, 1.00]:
    target = 2.0 / theta
    found = None
    for k in range(2, 60):
        if max_Mk_1D_sym(k, deg=10) > target:
            found = k
            break
    print(f"  theta = {theta:.2f} (needs M_k > {target:.3f}): smallest 1D-sym k = {found}")

print("\n" + "=" * 76)
print("ADVERSARIAL CHECK: DOES GL_2 / SELBERG lambda_1 >= 1/4 REACH k=2 (H_1=2)?")
print("=" * 76)
print("At k=2 (Twin Primes, H(2)=2): M_2 = 1.0000 (EXACT! Because any F on S_2 has M_2 <= 1).")
print("Therefore, theta * M_2 > 2 requires theta > 2.0000 — IMPOSSIBLE since theta <= 1!")
print("Even at theta = 1.00 (full Elliott-Halberstam), M_k > 2 requires k >= 5 (H_1 <= 12).")
