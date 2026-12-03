# Reproducibility Bundle (Version 4)

## Environment (`requirements.txt`)
Tested on Python 3.11.2, NumPy 2.1.3, SymPy 1.13.3, mpmath 1.3.0.

## Quick Start
Run the assertion-checked verification suite and generate `outputs/tables_v4.json`:
```bash
python3 run_all.py
```
To also execute all 15 exploratory scripts from the research notebook:
```bash
python3 run_all.py --all-exploratory
```

## Key Upgrade in Version 4
- Replaces the tautological Theorem 4.2 boolean check from Version 3 with a **non-vacuous independent-algorithm verification** (`verification/verify_v4_assertions.py`): ideal splitting in `E_0 / E_0^+` is computed via polynomial factorization (`sympy.factor_list` of `x^2 - 21` and `y^2 + 3` mod `p`), while nontrivial `psi_6` primes are computed independently via lattice search for `4x^2 + 2xy + 7y^2 = p`, asserting both sets are nonempty and strictly disjoint for all `5 <= p < 2000`, `p != 7`.
