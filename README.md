# Resolution of the Horodecki-Oppenheim-Winter No-Locking Conjecture for Logarithmic Negativity

**Author:** Lluis Eriksson (`editor@airr.science`)  
**License:** MIT  

## Overview

This repository accompanies the paper *"Resolution of the Horodecki-Oppenheim-Winter No-Locking Conjecture for Logarithmic Negativity"*, which proves Conjecture 5 of Horodecki, Oppenheim, and Winter (2009, `arXiv:0902.0912v2`) unconditionally in all finite dimensions and extends it to infinite-dimensional separable Hilbert spaces.

### Main Results

1. **Master Max-Correlation and Hybrid No-Locking Bound (Theorem 1):** For every finite-dimensional tripartite state $\rho_{CQAB}$ (block-diagonal on a classical register $C$ of dimension $d_C$, quantum register $Q$ of dimension $d_Q$),
   $$E_N(\rho_{CQA:B}) \le \frac{1}{2}\log_2 d_C + \log_2 d_Q + \frac{1}{2} I_{\max}^{\mathrm{prod}}(A:B)_\rho,$$
   where $I_{\max}^{\mathrm{prod}}(A:B)_\rho := \inf_{\sigma_A, \tau_B} D_{\max}(\rho_{AB} \| \sigma_A \otimes \tau_B)$. When $\rho_{AB} = \rho_A \otimes \rho_B$, this proves Horodecki-Oppenheim-Winter Conjecture 5 ($E_N(\rho_{XA:B}) \le \log_2 d_X$) and sharpens the bound by a factor of $2$ for classical registers ($E_N(\rho_{CA:B}) \le \frac{1}{2}\log_2 d_C$).
2. **Sharp Schatten-$p$ Phase Transition at $p = 2$ (Theorem 2):** For product marginals $\rho_{AB} = \rho_A \otimes \rho_B$, $\|\rho_{CQAB}^{T_B}\|_p \le d_C^{(2-p)/(2p)} d_Q^{1/p} \|\rho_A\|_p \|\rho_B\|_p$ holds for all $p \in [1, 2]$ (tight for all $p \in [1, 2]$), while an explicit classical-qubit symmetric/antisymmetric family violates the bound by $\Omega(d^{1 - 2/p}) \to \infty$ for every $p \in (2, \infty]$.
3. **Complete Equality Characterization, Spectral Rigidity, and Perfect-Square Obstruction (Theorem 3):** Complete necessary and sufficient characterization of equality in Theorem 1(2) and 1(3), proving $\dim Q_s \ge d_X$ for every nonzero eigenspace of $\rho_B$, and proving that classical-register equality $\|\rho_{CAB}^{T_B}\|_1 = \sqrt{d_C}$ is attainable in finite dimensions if and only if $d_C$ is a perfect square.
4. **Infinite-Dimensional Extension (Theorem 4):** Automatic trace-class membership and Schatten-$p$ bounds ($p \in [1, 2]$) for finite-dimensional $\mathcal{H}_X$ and arbitrary separable Hilbert spaces $\mathcal{H}_A, \mathcal{H}_B$.
5. **Sharp Necessity of the Product Hypothesis (Theorem 5):** Exact analysis of the single-qubit separable-marginal locking family with $I_{\max}^{\mathrm{prod}}(A:B) = \log_2 d$ and $\|\rho_{XAB}^{(d)\,T_B}\|_1 = 1 + \sqrt{d} > 2$ for all $d \ge 2$ (purely rational $64 \times 64$ certificate at $d = 4$ with trace norm $3 > 2$).
6. **Unconditional Mutual-Independence Bound (Corollary 6):** Discharges the sole unproven conjecture of Proposition 6 of Horodecki, Oppenheim, and Winter (2009), yielding $E_r^\infty(\rho_{AA':BB'}) \ge \frac{1}{2} I(A:B)$ unconditionally.

## Verification Layers

| Layer | Command | Scope |
|---|---|---|
| Layer 1: Exact zero-float $\mathbb{Q}$ | `python -W error verify/verify_zero_float.py` | `AST_AUDIT=(0,0,0)`, exact `fractions.Fraction` PSD, HS-invariance, saturation, $p>2$ violations, and $64\times 64$ rational locking modulus |
| Layer 2: 50-digit `mpmath` | `python -W error verify/hp_check.py` | `HP_ALL_PASS` at 55 digits (`dps=55`) across all families and infinite-dim truncations |
| Layer 3: Adversarial `pytest` | `pytest -v -W error tests/test_suite.py` | Positive certificates, adversarial negative controls, branding/dash/constant parity |
| Layer 4: Pure-`Init` Lean 4.36.0 | `cd lean && lake build --wfail && lake env lean -DwarningAsError=true AuditAxioms.lean` | 17 audited theorems, zero `sorry`/`admit`/`native_decide`, standard axioms $\subseteq \{\text{propext}, \text{Quot.sound}\}$ (zero `Classical.choice`) |
| Layer 5: Manuscript PDF | `paper/main.pdf` | Self-contained proofs, 2 figures, honest Lean scope table, Certificate Appendix |

## Honest Lean 4 Scope

The Lean 4.36.0 formalization (`lean/HorodeckiOppenheimWinter.lean`, Pure-`Init`, no Mathlib) formally verifies the finite-sum Cauchy-Schwarz factor (`cauchy_schwarz_fin`), the universal 6-index partial-transpose weighted Hilbert-Schmidt invariance (`weighted_hs_pt_invariance_B`, `weighted_hs_pt_invariance_full`), the master H\"older algebraic combination (`master_holder_combinator`), the eigenspace-separation rigidity lemma (`eigenspace_separation`), the universal perfect-square obstruction (`classical_equality_perfect_square` and corollaries for $d_C \in \{2, 3\}$), the universal symmetric/antisymmetric $p = 1$ bounds (`sym_asym_trace_norm_le_five_quarters`, `sym_asym_trace_norm_lt_sqrt2`), exact integer $p > 2$ violation certificates, and the $d = 4$ and universal $d \ge 2$ separable-locking certificates. Continuous operator-analytic steps (three-factor noncommutative H\"older inequality, spectral decomposition on $\mathbb{C}^n$, and infinite-dimensional Schatten duality) are proved analytically in `paper/main.pdf`.
