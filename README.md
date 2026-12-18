# Disproof of CGLMP Monogamy in All Dimensions d >= 3 and Unconditional Validation of the Kumari-Ghose-Mann Symmetric-Extendibility Criterion

Author: **Lluis Eriksson**  
License: **MIT**

## Overview

This repository provides a complete, five-layer reproducible verification and Pure-Init Lean 4.36.0 formalization resolving the two-qutrit $\mathrm{CGLMP}_3$ monogamy conjecture of Kumari, Ghose, and Mann (*Phys. Rev. A* **96**, 012128, 2017; `arXiv:1704.06516`) and its higher-dimensional $\mathrm{CGLMP}_d$ generalization across all local dimensions $d \ge 2$:

1. **Theorem 1 ($d = 3$):** Disproves $\mathrm{CGLMP}_3$ monogamy via two exact algebraic pure three-qutrit witnesses:
   - *(a) Rational Householder twist ($U_H = I_3 - \frac{2}{3}J_3$):* explicit single-digit integer state $w_{27}$ ($\|w_{27}\|^2 = 352$) achieving exact $\mathcal{I}_3(\rho_{AB}) = \mathcal{I}_3(\rho_{AC}) = (97 + 46\sqrt{3})/88 = 2.00766292\dots > 2$ ($6348 > 6241$), with exact twisted symmetry $\rho_{AC} = (U_H \otimes I_3)\rho_{AB}(U_H \otimes I_3) \ne \rho_{AB}$ (optimal eigenstate: $2.02081521\dots$).
   - *(b) Strictly inside Kumari-Ghose-Mann's 12-angle diagonal-phase family:* explicit 9-state integer witness $w_9$ achieving exact $\mathcal{I}_3(\rho_{AB}) = (144 + 84\sqrt{3})/143 = 2.02442145\dots > 2$ ($21168 > 20164$) and exact rational $\mathcal{I}_3(\rho_{AC}) = 288/143 = 2.01398601\dots > 2$ (balanced optimum: $2.02506504\dots$).
2. **Theorem 2 (All $d \ge 4$):** Disproves $\mathrm{CGLMP}_d$ monogamy unconditionally for every integer $d \ge 4$ using the *exact same two physical canonical Fourier observables* $(A_1, A_2)$ on Alice with opposite cyclic outcome relabeling $A_1' = (A_1 - 1)\bmod d$, $A_2' = (A_2 + 1)\bmod d$: certified directly in FLINT-Arb ball arithmetic for all $4 \le d \le 77$ and analytically via exact Faulhaber 1D reduction + FLINT-Arb $C^2$ trapezoidal bounds for all $d \ge d_0 = 78$.
3. **Theorem 3 (All $d \ge 2$):** Proves same-labeling shared-settings monogamy $B_{AB} + B_{AC} \preceq 4I$, unconditionally validating Kumari, Ghose, and Mann's intended symmetric-extendibility criterion for all $d \ge 2$ (no two-symmetrically extendible two-qudit state can violate $\mathrm{CGLMP}_d$).

## Verification Layers

Run `./verify_all.sh` (or each layer individually):

| Layer | Command | Scope |
|---|---|---|
| Zero-float FLINT-Arb | `python3 verify/verify_zero_float.py` | AST `(0,0,0)`; exact `Fraction`/SymPy for Theorem 1(a,b); raw-projector & LHV checks; symbolic Faulhaber 1D reduction; FLINT-Arb continuum bounds certifying $d_0 = 78$ and direct certification for all $4 \le d \le 77$. |
| 60-digit `mpmath` | `python3 verify/hp_check.py` | Independent 60-digit verification (`HP_ALL_PASS`) of all witnesses, optima, and direct 2D matrix checks. |
| LaTeX parity audit | `python3 verify/check_tex_parity.py` | Parses actual cells of Tables 1, 2, Bernstein table, and Appendix A matrices in `paper/main.tex` against verified JSON/Python data. |
| Adversarial `pytest` | `pytest -W error -v tests/test_adversarial.py` | 9 tests including shared-settings, common-shift, $d=2$ CHSH, and random two-symmetrically extendible state negative controls. |
| Pure-Init Lean 4.36.0 | `cd lean && lake clean && lake build --wfail && lake env lean CglmpMonogamy/AuditAxioms.lean && lake env leanchecker --fresh CglmpMonogamy` | Formalizes $\mathbb{Z}[\sqrt{3}]$, Theorem 1(a,b), Theorem 3 regrouping/symmetric-extension bounds, $d=2$ vs. $d\ge 3$ shift dichotomy, and exhaustive LHV bounds ($d=2,3,4$). Standard axioms $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$. |
