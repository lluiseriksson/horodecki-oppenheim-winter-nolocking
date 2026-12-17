"""Integrated regression and adversarial test suite for:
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verify"))
import verify_zero_float as vzf  # noqa: E402

Q = Fraction


def test_zero_float_ast_audit():
    audit = vzf.ast_audit_self()
    assert audit == (0, 0, 0), f"Expected AST_AUDIT=(0,0,0), got {audit}"


def test_committed_certificates_json_matches_regenerated():
    """Verify regenerated exact certificates match committed CERTIFICATES.json identically."""
    committed = json.loads((ROOT / "verify" / "CERTIFICATES.json").read_text(encoding="utf-8"))
    regenerated = vzf.compute_all_certificates()
    assert committed == regenerated


def test_all_exact_rational_certificates_pass():
    c1 = vzf.cert_1_master_proof_nonflat()
    assert c1["norm_B_sq"] == c1["norm_Z_sq"] == "2431057/2640625"
    assert c1["strict_gap"] == "2850193/2640625"
    assert c1["det_v_exact"] == "864/21125"
    assert c1["trace_norm_exact"] == "22853/21125"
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
    assert c3["d=8_trace_norm"] == "71/64"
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


def test_adversarial_psd_checker_regression_3x3_and_4x4():
    """Adversarial regression suite for exact_psd_rank:
    - 3x3 indefinite H = [[1,1,1],[1,2,0],[1,0,1]] (det = -1) must be rejected;
    - 3x3 all-ones J_3 must be accepted with exact rank 1;
    - 2x2 indefinite, zero-diagonal off-diagonal nonzero, asymmetric rejected;
    - 4x4 rank-2 PSD accepted with rank 2; 3x3 positive-diagonal indefinite rejected.
    """
    H_indef = [
        [Q(1), Q(1), Q(1)],
        [Q(1), Q(2), Q(0)],
        [Q(1), Q(0), Q(1)],
    ]
    assert not vzf.exact_psd_rank(H_indef)[0]

    J_3 = [[Q(1), Q(1), Q(1)] for _ in range(3)]
    assert vzf.exact_psd_rank(J_3) == (True, 1)

    # 3x3 positive-diagonal indefinite: [[1, 1, 1], [1, 1, 0], [1, 0, 1]] has det = -1
    H_indef2 = [
        [Q(1), Q(1), Q(1)],
        [Q(1), Q(1), Q(0)],
        [Q(1), Q(0), Q(1)],
    ]
    assert not vzf.exact_psd_rank(H_indef2)[0]

    # 4x4 rank-2 PSD = v1 v1^T + v2 v2^T
    v1 = [Q(1), Q(2), Q(-1), Q(3)]
    v2 = [Q(2), Q(-1), Q(4), Q(0)]
    G4 = [[v1[i] * v1[j] + v2[i] * v2[j] for j in range(4)] for i in range(4)]
    assert vzf.exact_psd_rank(G4) == (True, 2)

    # 2x2 controls
    assert not vzf.exact_psd_rank([[Q(1), Q(0)], [Q(0), Q(-1, 1000)]])[0]
    assert not vzf.exact_psd_rank([[Q(0), Q(1, 100)], [Q(1, 100), Q(1)]])[0]
    assert not vzf.exact_psd_rank([[Q(2), Q(1)], [Q(0), Q(2)]])[0]


def test_adversarial_block_psd_factor_sharpness():
    """Adversarial control: M <= d_X (I_X otimes Tr_X M) fails if d_X is reduced to 19/10."""
    M = vzf.mat_zeros(4, 4)
    for x in range(2):
        for xp in range(2):
            M[x * 2 + x][xp * 2 + xp] = Q(1)
    assert vzf.mat_eq(vzf.partial_trace_X(M, 2, 2), vzf.mat_eye(2))
    assert vzf.exact_psd_rank(vzf.mat_sub(vzf.mat_scale(Q(2), vzf.mat_eye(4)), M))[0]
    assert not vzf.exact_psd_rank(vzf.mat_sub(vzf.mat_scale(Q(19, 10), vzf.mat_eye(4)), M))[0]


def test_adversarial_non_product_breaks_weighted_hs_invariance():
    """Adversarial control: non-product weights break Lemma 3's weighted HS invariance."""
    w_bad = [Q(2), Q(4), Q(4), Q(3)]
    Y = vzf.mat_zeros(4, 4)
    Y[0][3] = Q(1)
    Y[3][0] = Q(1)
    Y_TB = vzf.partial_transpose_B(Y, 1, 2, 2)
    s_Y = sum(w_bad[r] * w_bad[c] * Y[r][c] * Y[r][c] for r in range(4) for c in range(4))
    s_TB = sum(w_bad[r] * w_bad[c] * Y_TB[r][c] * Y_TB[r][c] for r in range(4) for c in range(4))
    assert s_Y == Q(12) and s_TB == Q(32) and s_Y != s_TB


def test_adversarial_equality_commutation_perturbation():
    """Adversarial control for Theorem 3(1): perturbing the saturating projector Pi of
    Cert 2(a) so that [Pi_eps, I_X otimes rho_A otimes I_B] != 0 while preserving Tr_X(M_eps) = I_4
    strictly drops ||Z||_2^2 below d_X = 2.
    """
    # Take rho_A = diag(16/25, 9/25), rho_B = I_2/2 (so D^{1/2} = diag(4/5, 3/5) otimes (1/sqrt(2)) I_2;
    # note scaling D by 2 multiplies D^{1/2} by sqrt(2) and cancels in Tr(M P M P) / Tr(D)!).
    # In exact Q: use rho_A = diag(16/25, 9/25), rho_B = diag(1/2, 1/2), so D = (1/2) diag(16/25,16/25,9/25,9/25).
    # Wait: pick rho_B = diag(1/4, 1/4, 1/4, 1/4) (rational sqrt = 1/2) or keep D_half_sq = (1/2) diag(16/25, 16/25, 9/25, 9/25)
    # and compute ||Z||_2^2 = sum (M_{r,c}^2) * sqrt(p_r p_c) where for rho_B = I_2/2, sqrt(q_j q_{j'}) = 1/2 in Q!
    pA = [Q(16, 25), Q(9, 25)]
    sA = [Q(4, 5), Q(3, 5)]
    # Saturating Pi = I_A otimes |Phi_2^+><Phi_2^+|_{XB} on dX=2, dA=2, dB=2; M0 = 2 * Pi.
    M0 = vzf.mat_zeros(8, 8)
    for i in range(2):
        for x in range(2):
            for xp in range(2):
                M0[x * 4 + i * 2 + x][xp * 4 + i * 2 + xp] = Q(1)
    assert vzf.mat_eq(vzf.partial_trace_X(M0, 2, 4), vzf.mat_eye(4))
    # Compute ||Z||_2^2 = Tr(M P M P) where P_{xij} = sA[i] / sqrt(2), so P_{r} P_{c} = sA[i] * sA[ip] / 2 in Q!
    w_fac = [sA[i] for _ in range(2) for i in range(2) for _ in range(2)]
    def norm_Z_sq(M):
        s = Q(0)
        for r in range(8):
            for c in range(8):
                s += M[r][c] * M[r][c] * w_fac[r] * w_fac[c] / Q(2)
        return s

    assert norm_Z_sq(M0) == Q(2)

    # Now conjugate M0 by a rational orthogonal rotation O_XA on X otimes A that mixes A-eigenspaces
    # while leaving B untouched? Better: conjugate by a rational unitary R on X otimes A that does
    # NOT commute with I_X otimes rho_A! Specifically, let R = I_X otimes R_A otimes I_B?
    # No, if R_A acts on A alone, (I otimes R_A) commutes with Pi = I_A otimes Phi_{XB}!
    # Instead, mix (x=0, i=0) with (x=1, i=1) using a rational Givens rotation on X otimes A
    # (3/5, 4/5) that preserves Tr_X(M_eps) = I_4? Even simpler: let M_eps = (1/2) [[I_4, V], [V^T, I_4]]
    # where V = U_swap_B? Wait: take M0 = 2 * Pi and apply a controlled rotation on A conditioned on X:
    # W = |0><0|_X otimes I_A + |1><1|_X otimes G_A where G_A = (1/5)[[3, 4], [-4, 3]] is orthogonal on A!
    # Check: Tr_X(W M0 W^T) = (M0)_{00} + G_A (M0)_{11} G_A^T = (1/2) I_4 + (1/2) (G_A I_2 G_A^T otimes I_2) = I_4!!
    # Check: M_pert := W M0 W^T is STILL 2 * (orthogonal projector Pi_pert) with Tr_X(M_pert) = I_4,
    # YET Pi_pert does NOT commute with I_X otimes rho_A otimes I_B!
    G_A = [[Q(3, 5), Q(4, 5)], [Q(-4, 5), Q(3, 5)]]
    W = vzf.mat_zeros(8, 8)
    # x=0 block: I_4
    for k in range(4):
        W[k][k] = Q(1)
    # x=1 block: G_A otimes I_2
    GA_I2 = vzf.mat_kron(G_A, vzf.mat_eye(2))
    for r in range(4):
        for c in range(4):
            W[4 + r][4 + c] = GA_I2[r][c]
    M_pert = vzf.mat_mul(mat_mul_tmp := vzf.mat_mul(W, M0), vzf.mat_transpose(W))
    assert mat_mul_tmp is not None
    assert vzf.mat_eq(vzf.partial_trace_X(M_pert, 2, 4), vzf.mat_eye(4))
    assert vzf.exact_psd_rank(M_pert) == (True, 2)
    # Verify commutation with I_X otimes rho_A otimes I_B is broken!
    OpA = vzf.mat_kron(vzf.mat_eye(2), vzf.mat_kron(vzf.mat_diag(pA), vzf.mat_eye(2)))
    assert not vzf.mat_eq(vzf.mat_mul(M_pert, OpA), vzf.mat_mul(OpA, M_pert))
    # Verify ||Z||_2^2 strictly drops below d_X = 2!
    z_pert = norm_Z_sq(M_pert)
    assert z_pert < Q(2)


def test_adversarial_classical_dC2_cannot_reach_sqrt2():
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


def test_manuscript_branding_dashes_and_exact_equation_parity():
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    # Canonical author ASCII clean
    assert "Lluis Eriksson" in tex
    assert "Lluís" not in tex
    assert "Llu\\'is" not in tex
    assert "Llu\\'{i}s" not in tex
    # Zero forbidden dashes anywhere in main.tex
    assert "--" not in tex
    assert "\u2014" not in tex
    assert "\u2013" not in tex
    assert "\\textemdash" not in tex
    assert "\\textendash" not in tex
    # Honest Lean scope: never say "axiom-free" or "no axioms"
    assert "axiom-free" not in tex.lower()
    assert "no axioms" not in tex.lower()
    # Exact equation-level parity with verify/CERTIFICATES.json
    certs = json.loads((ROOT / "verify" / "CERTIFICATES.json").read_text(encoding="utf-8"))
    assert certs["cert_1_master_proof_nonflat"]["norm_Z_sq"] == "2431057/2640625"
    assert certs["cert_1_master_proof_nonflat"]["trace_norm_exact"] == "22853/21125"
    assert "\\frac{2431057}{2640625}" in tex
    assert "\\frac{2850193}{2640625}" in tex
    assert "\\frac{22853}{21125}" in tex
    assert "\\frac{1728}{21125}" in tex
    assert "1.0817988165680473372781065088757396449704142011834" in tex
    assert "$2$ & $5/4$   & $6$ & $736$  & $512$  & $23/16$" in tex
    assert "$4$ & $19/16$ & $4$ & $736$  & $512$  & $23/16$" in tex
    assert "$8$ & $71/64$ & $3$ & $1198$ & $1024$ & $599/512$" in tex
