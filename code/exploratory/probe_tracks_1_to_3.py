import math
import numpy as np
import sympy as sp

print("=" * 76)
print("TRACK 1: ALPOGE'S qN = M^k + R QUADRIC / ITERATED-PARSEVAL TOY MODEL")
print("         & ADVERSARIAL SHIFTED TWIN-PRIME TEST")
print("=" * 76)

# Alpoge remark.pdf fn. 3:
# LHS = sum_{h, x1,...,xk in F_q} t(x1)...t(xk) * e_q(h * (x1*x2 + x3*x4 + ... + x_{k-1}*x_k))
#     = q * N  (where N = weighted count of zeros of the path quadric)
# RHS = M^k + R, where M = sum_x t(x) (the h=0 mode),
# and R = sum_{h != 0} (sum_{x,y} t(x)*t(y)*e_q(h*x*y))^(k/2) for even k.

def test_alpoge_quadric(q, t, k=4):
    # Compute S(h) = sum_{x,y in F_q} t(x) t(y) e_q(h x y) for h = 0..q-1
    # Using exact DFT: for fixed h != 0, sum_y t(y) e_q(h x y) = T_hat(h*x mod q)
    # where T_hat(u) = sum_y t(y) e_q(u y)
    idx = np.arange(q)
    # DFT with +2pi i / q
    T_hat = np.fft.ifft(t) * q  # ifft computes (1/q) sum t(y) exp(+2pi i u y / q)
    M = np.sum(t)
    S_h = np.zeros(q, dtype=np.complex128)
    S_h[0] = M * M
    for h in range(1, q):
        hx = (h * idx) % q
        S_h[h] = np.sum(t * T_hat[hx])
    m = k // 2
    RHS_h0 = M**k
    R = np.sum(S_h[1:]**m)
    qN = RHS_h0 + R
    # Check Parseval bound on |S_h| for h != 0:
    # sum_{h=1}^{q-1} |S_h|^2 = q * sum_{u} (sum_{xy=u} t(x)t(y))^2 - M^4
    # In particular |R| <= (q-1) * max_{h!=0} |S_h|^m, or by Cauchy-Schwarz for k=4:
    # R = sum_{h!=0} S_h^2, and if t is real, S_h is NOT necessarily real unless t(-x)=t(x)!
    return qN.real, RHS_h0.real, R.real, np.max(np.abs(S_h[1:])), np.sqrt(np.mean(np.abs(S_h[1:])**2))

# Test 1A: Prime-indicator weight on F_q (t(x) = 1 if x is prime < q else 0)
print("\n[1A] Alpoge Quadric with Prime Indicator t(x) = 1_{x prime < q}, k=4:")
for q in [101, 251, 509, 1009]:
    t = np.zeros(q)
    for p in sp.primerange(2, q):
        t[p] = 1.0
    qN, Mk, R, max_S, rms_S = test_alpoge_quadric(q, t, k=4)
    print(f"  q={q:4d}: M={np.sum(t):5.0f}, M^4={Mk:12.1f}, R={R:+12.1f}, R/M^4={R/Mk:+.5f}, max|S_h|={max_S:7.2f}, rms|S_h|={rms_S:6.2f}")

# Test 1B: Shifted Bilinear Quadric for Twin Primes!
# Suppose we try to detect twin primes via:
#   sum_{h in F_q} sum_{x, y} t(x) t(y) e_q(h * (y - x - 2)) = q * (# twin primes mod q)
# Compare the h=0 mode (M^2) vs the h != 0 remainder R_twin!
print("\n[1B] Adversarial Test: Linear Shift e_q(h(y - x - 2)) vs Quadric e_q(h(x1*x2 + ...)):")
for q in [101, 251, 509, 1009]:
    t = np.zeros(q)
    for p in sp.primerange(2, q):
        t[p] = 1.0
    T_hat = np.fft.ifft(t) * q  # sum t(y) e_q(h y)
    h_idx = np.arange(q)
    phase = np.exp(-2j * np.pi * 2 * h_idx / q)
    # For each h: sum_{x,y} t(x)t(y) e_q(h(y-x-2)) = |T_hat(h)|^2 * e_q(-2h)
    terms = (np.abs(T_hat)**2) * phase
    M2 = terms[0].real
    R_twin = np.sum(terms[1:]).real
    qN_twin = M2 + R_twin
    # Note: N_twin = qN_twin / q = exact count of (p1, p2) primes < q with p2 - p1 === 2 (mod q)
    # Adversarial check: how big is |R_twin| compared to M^2 and q*N_twin?
    sum_abs = np.sum(np.abs(terms[1:]))
    print(f"  q={q:4d}: q*N_twin={qN_twin:8.1f} (N={qN_twin/q:4.1f}), M^2={M2:9.1f}, R_twin={R_twin:+9.1f}, sum|term_h|={sum_abs:10.1f}")
    # Notice: R_twin is NEGATIVE or POSITIVE and of size ~ M^2, while sum |term_h| = q*M - M^2 >> q*N_twin!

# Test 1C: What about a SHIFTED QUADRIC? e.g. x1*(x2+2) + x3*(x4+2) = 0?
# Does a shifted quadric isolate twin primes? No, it counts solutions to x1(x2+2) + x3(x4+2) = 0 (4-variable bilinear),
# NOT x2 = x1 + 2! What about x1*x2 - (x1+2)*(x2-2) = 2(x1 - x2 + 2) -> collapses to linear shift!
print("\n[1C] Algebraic identity check: x1*x2 - (x1+2)*(x2-2) = 2*(x1 - x2 + 2) (reduces to linear shift!).")

print("\n" + "=" * 76)
print("TRACK 2: AVERAGING R_Q(x) OVER MODULI Q (ONE-SIDED vs TWO-SIDED BARRIER)")
print("=" * 76)
# Compute the actual smoothed prime-power error R_Q(x) for Q in [1..Q_max] at x = 50,000
# Here we use the classical smoothed sum S_Q(x) = sum_{n<=x, n=1 mod Q} Lambda(n) (1/n - 1/x)
# minus (log x - gamma - 1 - sum_{p|Q} log p/(p-1)) / phi(Q) ... wait, let's use exact Chebyshev
# E(x; Q, 1) = psi(x; Q, 1) - x / phi(Q) to test Bombieri-Vinogradov / Elliott-Halberstam cancellation!
X = 50_000
lam = np.zeros(X + 1, dtype=np.float64)
for p in sp.primerange(2, X + 1):
    lp = math.log(p)
    pk = p
    while pk <= X:
        lam[pk] = lp
        pk *= p

print(f"Testing psi(X; Q, 1) - X/phi(Q) at X = {X} (sqrt(X) = {math.sqrt(X):.1f}):")
for Q_max in [50, 100, 223, 500, 1000, 2000]:
    signed_sum = 0.0
    abs_sum = 0.0
    pos_part_sum = 0.0
    for Q in range(2, Q_max + 1):
        # psi(X; Q, 1)
        psi_Q1 = np.sum(lam[1::Q])
        phi_Q = sp.totient(Q)
        err = psi_Q1 - X / phi_Q
        signed_sum += err
        abs_sum += abs(err)
        pos_part_sum += max(err, 0.0)
    # Compare against X / log(X)
    scale = X / math.log(X)
    print(f"  Q_max={Q_max:4d} (X^{math.log(Q_max)/math.log(X):.3f}): sum(err)={signed_sum:+10.1f}, sum|err|={abs_sum:10.1f} ({abs_sum/scale:.3f} * X/log X), sum(err_+)={pos_part_sum:10.1f}")

print("\n" + "=" * 76)
print("TRACK 3: CLEMENT'S THEOREM & CM THETA DERIVATIVE CONGRUENCE TEST")
print("=" * 76)
# Clement (1949): (n, n+2) are twin primes <=> 4*((n-1)! + 1) + n === 0 (mod n*(n+2)) for n >= 2.
# Verify Clement's theorem up to n = 100, and test whether lemniscate derivatives c_n = sl^(n)(0)
# satisfy any analogous congruence mod p*(p+2) or mod p^2!
clement_hits = []
actual_twins = []
for n in range(3, 100, 2):
    lhs = 4 * (math.factorial(n - 1) + 1) + n
    if lhs % (n * (n + 2)) == 0:
        clement_hits.append(n)
    if sp.isprime(n) and sp.isprime(n + 2):
        actual_twins.append(n)
print(f"Clement's theorem hits (n < 100): {clement_hits}")
print(f"Actual twin primes     (n < 100): {actual_twins}")
print(f"Exact match: {clement_hits == actual_twins}")

# Now test: for inert primes p = 3 mod 4, what is c_p = sl^(p)(0) mod p^2?
# (Recall sl^(n)(0) is nonzero only for n = 4k+1! So p = 3 mod 4 has c_p = 0,
# and c_{p+2} has p+2 = 1 mod 4! WAIT A SECOND!!)
print("\n[3B] WAIT A SECOND! Check c_{p+2} = sl^(p+2)(0) when p = 3 (mod 4) and p+2 is prime (= 1 mod 4)!")
# Compute c_n up to n = 61
N_max = 61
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

# For n = 4k+1 up to 61, check v_p(c_n) for p = n-2 (inert) AND c_n mod n (when n is prime = 1 mod 4)!
for n in range(5, N_max + 1, 4):
    val = int(c[n])
    p_inert = n - 2
    is_p_prime = sp.isprime(p_inert)
    is_n_prime = sp.isprime(n)
    vp = 0
    tmp = abs(val)
    if is_p_prime:
        while tmp % p_inert == 0:
            vp += 1
            tmp //= p_inert
    mod_n = val % n if is_n_prime else None
    tag = "TWIN PAIR!" if (is_p_prime and is_n_prime) else ("p=n-2 prime" if is_p_prime else ("n prime" if is_n_prime else "neither"))
    print(f"  n={n:2d} (p={p_inert:2d}): [{tag:11s}] v_p(c_n)={vp}, c_n mod n = {mod_n}")
