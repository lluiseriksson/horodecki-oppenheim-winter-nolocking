"""Adversarial and reproducibility test suite for:
  "Resolution of the Horodecki-Oppenheim-Winter No-Locking Conjecture
   for Logarithmic Negativity"

Author: Lluis Eriksson
License: MIT
"""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
import verify_zero_float as vzf  # noqa: E402

Q = Fraction


def test_zero_float_ast_audit():
    audit = vzf.ast_audit_self()
    assert audit == (0, 0, 0), f"Expected AST_AUDIT=(0,0,0), got {audit}"


def test_all_exact_rational_certificates_pass():
    c1 = vzf.cert_1_master_proof_nonflat()
    assert c1["norm_B_sq"] == c1["norm_Z_sq"] == "2431057/2640625"
    assert Q(c1["norm_Z_sq"]) < Q(c1["bound_dX"])

    c2 = vzf.cert_2_exact_equality_quantum_and_classical()
    assert c2["quantum_dX2_trace_norm"] == "2"
    assert c2["quantum_dX2_frob_sq"] == "5/8"
    assert c2["quantum_dX3_trace_norm"] == "3"
    assert c2["classical_dC4_trace_norm"] == "2"

    c3 = vzf.cert_3_schatten_p_phase_transition()
    assert c3["d=2_trace_norm"] == "5/4"
    assert c3["d=3_trace_norm"] == "11/9"
    assert c3["d=4_trace_norm"] == "19/16"
    assert c3["strict_p_gt_2_violations"]["d=2_p=6"]["ratio_p_power"] == "23/16"
    assert c3["strict_p_gt_2_violations"]["d=4_p=4"]["ratio_p_power"] == "23/16"
    assert c3["strict_p_gt_2_violations"]["d=8_p=3"]["ratio_p_power"] == "599/512"

    c4 = vzf.cert_4_separable_locking_d4()
    assert c4["trace_norm_exact"] == "3"
    assert c4["rank_rho"] == 4
    assert c4["rank_abs_rho_TB"] == 40
    assert int(c4["trace_norm_exact"]) > c4["no_locking_product_bound"]
    assert int(c4["trace_norm_exact"]) <= c4["master_bound_exact"]

    c5 = vzf.cert_5_dmax_correlated_nonproduct()
    assert c5["lambda"] == "2"
    assert c5["norm_Z_sq"] == "4"
    assert c5["trace_norm_exact"] == "2"


def test_adversarial_non_psd_rejected():
    """Adversarial control: exact_psd_rank must reject indefinite and asymmetric matrices."""
    indef = [[Q(1), Q(0)], [Q(0), Q(-1, 1000)]]
    ok, _ = vzf.exact_psd_rank(indef)
    assert not ok

    # Zero diagonal with nonzero off-diagonal is never PSD
    zero_diag_bad = [[Q(0), Q(1, 100)], [Q(1, 100), Q(1)]]
    ok2, _ = vzf.exact_psd_rank(zero_diag_bad)
    assert not ok2

    # Asymmetric matrix rejected
    asym = [[Q(2), Q(1)], [Q(0), Q(2)]]
    ok3, _ = vzf.exact_psd_rank(asym)
    assert not ok3


def test_adversarial_block_psd_factor_sharpness():
    """Adversarial control: M <= d_X (I_X otimes Tr_X M) fails if d_X is replaced by d_X - 1/10."""
    # Maximally entangled |Phi_2^+><Phi_2^+| on X (dim 2) x E (dim 2):
    # M = 2 |Phi_2^+><Phi_2^+| has Tr_X(M) = I_2 and top eigenvalue 2 = d_X.
    M = vzf.mat_zeros(4, 4)
    for x in range(2):
        for xp in range(2):
            M[x * 2 + x][xp * 2 + xp] = Q(1)
    assert vzf.mat_eq(vzf.partial_trace_X(M, 2, 2), vzf.mat_eye(2))
    assert vzf.exact_psd_rank(vzf.mat_sub(vzf.mat_scale(Q(2), vzf.mat_eye(4)), M))[0]
    # Tighter factor 19/10 fails PSD!
    assert not vzf.exact_psd_rank(vzf.mat_sub(vzf.mat_scale(Q(19, 10), vzf.mat_eye(4)), M))[0]


def test_adversarial_non_product_breaks_weighted_hs_invariance():
    """Adversarial control: weighted HS invariance (Lemma 3) requires D to be a product state.
    Perturbing D to a non-product diagonal state destroys ||B||_2^2 = ||Z||_2^2.
    """
    # dX=1, dA=2, dB=2: non-product diagonal D_bad = diag(1/2, 1/8, 1/8, 1/4)
    # Weights w = [1/2, 1/8, 1/8, 1/4] (squared roots -> use w_inv directly as D_bad^{-1/2})
    w_bad = [Q(2), Q(4), Q(4), Q(3)]  # non-factorizable: 2*3 != 4*4
    # Simple Hermitian matrix Y with nonzero (0,0)-(1,1) entry: r=0 (i=0,j=0), c=3 (i'=1,j'=1)
    Y = vzf.mat_zeros(4, 4)
    Y[0][3] = Q(1)
    Y[3][0] = Q(1)
    Y_TB = vzf.partial_transpose_B(Y, 1, 2, 2)
    # Sum w_bad[r] * w_bad[c] * Y[r][c]^2 vs Y_TB[r][c]^2
    s_Y = sum(w_bad[r] * w_bad[c] * Y[r][c] * Y[r][c] for r in range(4) for c in range(4))
    s_TB = sum(w_bad[r] * w_bad[c] * Y_TB[r][c] * Y_TB[r][c] for r in range(4) for c in range(4))
    assert s_Y == Q(12) and s_TB == Q(32) and s_Y != s_TB


def test_adversarial_classical_dC2_cannot_reach_sqrt2():
    """Adversarial control: sym/asym classical-qubit family stays strictly below sqrt(2) for all d."""
    for d in [2, 3, 4, 5, 10, 50]:
        tn = Q(1) + Q(d - 1, d * d)
        assert tn <= Q(5, 4)
        assert tn * tn < Q(2)


def test_hp_check_passes():
    res = subprocess.run(
        [sys.executable, "-W", "error", str(ROOT / "verify" / "hp_check.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "HP_ALL_PASS" in res.stdout


def test_manuscript_branding_dashes_and_constant_parity():
    tex_path = ROOT / "paper" / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")
    # Canonical author ASCII clean
    assert "Lluis Eriksson" in tex
    assert "Lluís" not in tex
    assert "Llu\\'is" not in tex
    assert "Llu\\'{i}s" not in tex
    # Zero forbidden dashes in prose
    assert "--" not in tex
    assert "\u2014" not in tex
    assert "\u2013" not in tex
    assert "\\textemdash" not in tex
    assert "\\textendash" not in tex
    # Exact constant parity with verify/CERTIFICATES.json
    cert_path = ROOT / "verify" / "CERTIFICATES.json"
    certs = json.loads(cert_path.read_text(encoding="utf-8"))
    assert "2431057" in tex and "2640625" in tex and "2850193" in tex
    assert certs["cert_1_master_proof_nonflat"]["norm_Z_sq"] == "2431057/2640625"
    assert "5/8" in tex
    assert "5/4" in tex and "11/9" in tex and "19/16" in tex
    assert "736" in tex and "512" in tex and "1198" in tex and "1024" in tex
    assert "23/16" in tex and "599/512" in tex
    assert "1.08179881656804733727810650888" in tex
    # Honest Lean scope: never say "axiom-free" or "no axioms"
    assert "axiom-free" not in tex.lower()
    assert "no axioms" not in tex.lower()
