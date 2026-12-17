# Resolution of the Horodecki-Oppenheim-Winter No-Locking Conjecture for Logarithmic Negativity

**Author:** Lluis Eriksson (`editor@airr.science`)  
**License:** MIT  

## Overview

This repository accompanies the paper *"Resolution of the Horodecki-Oppenheim-Winter No-Locking Conjecture for Logarithmic Negativity"*, which proves Conjecture 5 of Horodecki, Oppenheim, and Winter (2009, `arXiv:0902.0912v2`) unconditionally in all finite dimensions and extends it to infinite-dimensional separable Hilbert spaces.

### Main Results

1. **Master Max-Correlation and Hybrid No-Locking Bound (Theorem 1):** For every finite-dimensional tripartite state $\rho_{CQAB}$ (block-diagonal on a classical register $C$ of dimension $d_C$, quantum register $Q$ of dimension $d_Q$),
   $$E_N(\rho_{CQA:B}) \le \frac{1}{2}\log_2 d_C + \log_2 d_Q + \frac{1}{2} I_{\max}^{\mathrm{prod}}(A:B)_\rho,$$
   where $I_{\max}^{\mathrm{prod}}(A:B)_\rho := \inf_{\sigma_A, \tau_B} D_{\max}(\rho_{AB} \| \sigma_A \otimes \tau_B)$ (the ${}^3 I_{\max}$ convention of Ciganovi\'c, Beaudry, and Renner, 2014). When $\rho_{AB} = \rho_A \otimes \rho_B$, this proves Horodecki-Oppenheim-Winter Conjecture 5 ($E_N(\rho_{XA:B}) \le \log_2 d_X$) and sharpens the bound by a factor of $2$ for classical registers ($E_N(\rho_{CA:B}) \le \frac{1}{2}\log_2 d_C$).
2. **Sharp Schatten-$p$ Phase Transition at $p = 2$ (Theorem 2):** For product marginals $\rho_{AB} = \rho_A \otimes \rho_B$, $\|\rho_{CQAB}^{T_B}\|_p \le d_C^{(2-p)/(2p)} d_Q^{1/p} \|\rho_A\|_p \|\rho_B\|_p$ holds for all $p \in [1, 2]$ (attained across all $p \in [1, 2]$ for $d_C = 1$), while an explicit classical-qubit symmetric/antisymmetric family violates the bound by $\Omega(d^{1 - 2/p}) \to \infty$ for every $p \in (2, \infty]$.
3. **Complete Equality Characterization, Spectral Rigidity, and Perfect-Square Obstruction (Theorem 3):** Complete necessary and sufficient characterization of equality in Theorem 1(2) and 1(3), proving $\dim Q_s \ge d_X$ for every nonzero eigenspace of $\rho_B$, and proving that classical-register equality $\|\rho_{CAB}^{T_B}\|_1 = \sqrt{d_C}$ is attainable in finite dimensions if and only if $d_C$ is a perfect square.
4. **Infinite-Dimensional Extension (Theorem 4):** Automatic $\mathcal{S}_p$ membership ($p \in [1, 2]$, in particular trace-class) and Schatten-$p$ bounds for finite-dimensional $\mathcal{H}_X$ and arbitrary separable Hilbert spaces $\mathcal{H}_A, \mathcal{H}_B$.
5. **Separable-Marginal Locking and Tightness of the $1/2$ Exponent (Theorem 5):** Exact analysis of the single-qubit separable-marginal locking family with $I_{\max}^{\mathrm{prod}}(A:B) = \log_2 d$ and $\|\rho_{XAB}^{(d)\,T_B}\|_1 = 1 + \sqrt{d} > 2$ for all $d \ge 2$ (purely rational $64 \times 64$ certificate at $d = 4$ with trace norm $3 > 2$).
6. **Unconditional Mutual-Independence Bound (Corollary 1):** Combining Theorem 1(2) with a self-contained binary relative-entropy argument establishes Proposition 6 of Horodecki, Oppenheim, and Winter (2009) unconditionally: $E_r^\infty(\rho_{AA':BB'}) \ge \frac{1}{2} I(A:B)$.

## Verification Layers

| Layer | Command | Scope |
|---|---|---|
| Layer 1: Exact rational $\mathbb{Q}$ | `python -W error verify/verify_zero_float.py --check` | Syntactic `AST_AUDIT=(0,0,0)`, exact Schur-complement PSD/rank verifier, exact rational Cert 1 trace norm `22853/21125`, saturation, $p>2$ violations, and $64\times 64$ rational locking modulus |
| Layer 2: High-precision `mpmath` | `python -W error verify/hp_check.py` | 60-digit working precision (`dps=60`, tol `1e-45`, 50 printed digits, `HP_ALL_PASS`) reconstructing all 5 certificates and concrete finite-rank truncated matrices ($K = 1, 2, 3$) |
| Layer 3: Regression & adversarial `pytest` | `pytest -v -W error tests/test_suite.py` | Regenerated-vs-committed JSON match, $3\times 3$/$4\times 4$ PSD regressions, equality-commutation perturbation test, equation-level manuscript parity |
| Layer 4: Pure-`Init` Lean 4.36.0 | `cd lean && lake build --wfail && lake env lean -DwarningAsError=true AuditAxioms.lean` | 26 theorems & 2 definitions (17 core theorems audited via strict CI whitelist parser to standard axioms $\subseteq \{\text{propext}, \text{Quot.sound}\}$, zero `Classical.choice`) |
| Layer 5: Manuscript PDF | `cd paper && pdflatex main.tex` (CI verified) | Self-contained proofs, 2 figures, honest Lean scope table, Certificate Appendix, zero warnings/overfull/underfull |

## Honest Lean 4 Scope

The Pure-`Init` Lean 4.36.0 module (`lean/HorodeckiOppenheimWinter.lean`, no Mathlib) formally verifies the discrete $\mathbb{N}$/$\mathbb{Z}$ algebraic, combinatorial, number-theoretic, and integer-certificate core steps (see Table 1 in `paper/main.pdf`): integer-valued finite-sum Cauchy-Schwarz (`cauchy_schwarz_fin`), integer-array 6-index partial-transpose swap invariance (`weighted_hs_pt_invariance_B`, `weighted_hs_pt_invariance_full`), the natural-number scalar combination step (`master_holder_combinator`), positive-natural eigenspace separation (`eigenspace_separation`), the universal perfect-square arithmetic implication (`classical_equality_perfect_square` and corollaries for $d_C \in \{2, 3\}$), cleared-denominator symmetric/antisymmetric $p = 1$ bounds, exact integer $p > 2$ violation certificates, and the $d = 4$ / $d \ge 2$ integer locking reductions. Continuous real/complex operator-analytic steps (three-factor noncommutative H\"older inequality, spectral decomposition on $\mathbb{C}^n$, partial-transpose operator calculus, and infinite-dimensional $\mathcal{S}_p$ duality) are proved analytically in `paper/main.pdf`.
