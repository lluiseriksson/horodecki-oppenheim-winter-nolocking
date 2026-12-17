"""Exact rational (zero-float) verification suite for the resolution of the
Horodecki-Oppenheim-Winter (2009) no-locking conjecture for logarithmic negativity.

Author: Lluis Eriksson
License: MIT

Every algebraic, spectral, positive-semidefinite, and norm certificate is checked
exclusively over Q using Python's fractions.Fraction with zero floating-point
operations (AST_AUDIT = (0, 0, 0)).
"""

import ast
import json
from fractions import Fraction
from pathlib import Path

Q = Fraction
ZERO = Q(0)
ONE = Q(1)


def mat_zeros(m, n):
    return [[ZERO for _ in range(n)] for _ in range(m)]


def mat_eye(n):
    M = mat_zeros(n, n)
    for i in range(n):
        M[i][i] = ONE
    return M


def mat_add(A, B):
    m, n = len(A), len(A[0])
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(m)]


def mat_sub(A, B):
    m, n = len(A), len(A[0])
    return [[A[i][j] - B[i][j] for j in range(n)] for i in range(m)]


def mat_scale(c, A):
    return [[c * x for x in row] for row in A]


def mat_mul(A, B):
    m, k, n = len(A), len(A[0]), len(B[0])
    C = mat_zeros(m, n)
    for i in range(m):
        Ai = A[i]
        Ci = C[i]
        for t in range(k):
            a = Ai[t]
            if a != ZERO:
                Bt = B[t]
                for j in range(n):
                    b = Bt[j]
                    if b != ZERO:
                        Ci[j] += a * b
    return C


def mat_transpose(A):
    m, n = len(A), len(A[0])
    return [[A[i][j] for i in range(m)] for j in range(n)]


def mat_eq(A, B):
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        return False
    for i in range(len(A)):
        for j in range(len(A[0])):
            if A[i][j] != B[i][j]:
                return False
    return True


def mat_trace(A):
    s = ZERO
    for i in range(len(A)):
        s += A[i][i]
    return s


def mat_frob_sq(A):
    s = ZERO
    for row in A:
        for x in row:
            s += x * x
    return s


def mat_kron(A, B):
    ma, na = len(A), len(A[0])
    mb, nb = len(B), len(B[0])
    C = mat_zeros(ma * mb, na * nb)
    for i in range(ma):
        for j in range(na):
            a = A[i][j]
            if a != ZERO:
                for p in range(mb):
                    for q in range(nb):
                        b = B[p][q]
                        if b != ZERO:
                            C[i * mb + p][j * nb + q] = a * b
    return C


def mat_diag(vals):
    n = len(vals)
    M = mat_zeros(n, n)
    for i, v in enumerate(vals):
        M[i][i] = v
    return M


def partial_trace_X(M, dX, dAB):
    R = mat_zeros(dAB, dAB)
    for x in range(dX):
        ox = x * dAB
        for i in range(dAB):
            for j in range(dAB):
                R[i][j] += M[ox + i][ox + j]
    return R


def partial_transpose_B(M, dX, dA, dB):
    D = dX * dA * dB
    R = mat_zeros(D, D)
    stride_X = dA * dB
    for x in range(dX):
        for i in range(dA):
            for j in range(dB):
                r_idx = x * stride_X + i * dB + j
                for xp in range(dX):
                    for ip in range(dA):
                        for jp in range(dB):
                            c_idx = xp * stride_X + ip * dB + jp
                            src_r = x * stride_X + i * dB + jp
                            src_c = xp * stride_X + ip * dB + j
                            val = M[src_r][src_c]
                            if val != ZERO:
                                R[r_idx][c_idx] = val
    return R


def exact_psd_rank(M):
    """Exact rational symmetric congruence check for positive semidefiniteness.
    Returns (is_psd, rank). Uses exact Gaussian symmetric elimination over Q.
    """
    n = len(M)
    for i in range(n):
        for j in range(i + 1, n):
            if M[i][j] != M[j][i]:
                return (False, -1)
    A = [row[:] for row in M]
    rank = 0
    for k in range(n):
        # Find a nonzero diagonal pivot in [k..n-1]
        piv = -1
        for i in range(k, n):
            if A[i][i] < ZERO:
                return (False, -1)
            if A[i][i] > ZERO and piv == -1:
                piv = i
        if piv == -1:
            # All remaining diagonals are 0; PSD iff entire remaining block is 0
            for i in range(k, n):
                for j in range(k, n):
                    if A[i][j] != ZERO:
                        return (False, -1)
            return (True, rank)
        if piv != k:
            A[k], A[piv] = A[piv], A[k]
            for i in range(n):
                A[i][k], A[i][piv] = A[i][piv], A[i][k]
        d = A[k][k]
        rank += 1
        for i in range(k + 1, n):
            factor = A[i][k]
            if factor != ZERO:
                ratio = factor / d
                for j in range(k + 1, n):
                    if A[k][j] != ZERO:
                        A[i][j] -= ratio * A[k][j]
                A[i][k] = ZERO
                A[k][i] = ZERO
    return (True, rank)


def sylvester_hadamard_4():
    s = Q(1, 2)
    return [
        [s, s, s, s],
        [s, -s, s, -s],
        [s, s, -s, -s],
        [s, -s, -s, s],
    ]


def cert_1_master_proof_nonflat():
    """Cert 1: Exact rational verification of every step of Theorem 1 on a
    non-commuting, non-flat-spectrum tripartite state (dX=2, dA=2, dB=2).
    """
    dX, dA, dB = 2, 2, 2
    pA = [Q(16, 25), Q(9, 25)]       # sqrt = [4/5, 3/5]
    pB = [Q(144, 169), Q(25, 169)]   # sqrt = [12/13, 5/13]
    sA = [Q(4, 5), Q(3, 5)]
    sB = [Q(12, 13), Q(5, 13)]

    rho_A = mat_diag(pA)
    rho_B = mat_diag(pB)
    D_mat = mat_kron(rho_A, rho_B)
    D_half = mat_kron(mat_diag(sA), mat_diag(sB))
    D_inv_half = mat_kron(mat_diag([ONE / x for x in sA]), mat_diag([ONE / x for x in sB]))

    # Entangling rational Householder reflection U = I_4 - (2/25) u u^T, u = (2, 1, 2, 4)
    u = [Q(2), Q(1), Q(2), Q(4)]
    H = [[(ONE if i == j else ZERO) - Q(2, 25) * u[i] * u[j] for j in range(4)] for i in range(4)]
    assert mat_eq(mat_mul(H, mat_transpose(H)), mat_eye(4))

    # M = (1/2) [[I_4, H], [H^T, I_4]]: rank-4 PSD with Tr_X(M) = I_4
    M = mat_zeros(8, 8)
    half = Q(1, 2)
    for i in range(4):
        M[i][i] = half
        M[4 + i][4 + i] = half
        for j in range(4):
            M[i][4 + j] = half * H[i][j]
            M[4 + i][j] = half * H[j][i]

    ok_M, rk_M = exact_psd_rank(M)
    assert ok_M and rk_M == 4
    assert mat_eq(partial_trace_X(M, dX, 4), mat_eye(4))

    # Block-PSD bound: dX * I - M >= 0
    ok_gap, rk_gap = exact_psd_rank(mat_sub(mat_scale(Q(dX), mat_eye(8)), M))
    assert ok_gap and rk_gap == 8  # strictly < 2I because M has eigenvalues 0 and 1!

    # Construct rho_{XAB} = (I_X \otimes D^{1/2}) M (I_X \otimes D^{1/2})
    L = mat_kron(mat_eye(dX), D_half)
    rho = mat_mul(mat_mul(L, M), L)
    ok_rho, rk_rho = exact_psd_rank(rho)
    assert ok_rho and rk_rho == 4
    assert mat_trace(rho) == ONE
    assert mat_eq(partial_trace_X(rho, dX, 4), D_mat)

    # Verify M recovery: (I_X \otimes D^{-1/2}) rho (I_X \otimes D^{-1/2}) == M
    Linv = mat_kron(mat_eye(dX), D_inv_half)
    assert mat_eq(mat_mul(mat_mul(Linv, rho), Linv), M)

    # Exact rational weighted Hilbert-Schmidt invariance (Step 3 of Theorem 1):
    # ||B||_2^2 = sum |rho^{T_B}_{(x,i,j),(x',i',j')}|^2 / (sA[i]*sB[j]*sA[i']*sB[j'])
    # ||Z||_2^2 = sum |rho_{(x,i,j),(x',i',j')}|^2 / (sA[i]*sB[j]*sA[i']*sB[j'])
    rho_TB = partial_transpose_B(rho, dX, dA, dB)
    w = [sA[i] * sB[j] for _ in range(dX) for i in range(dA) for j in range(dB)]
    norm_B_sq = ZERO
    norm_Z_sq = ZERO
    for r in range(8):
        for c in range(8):
            denom = w[r] * w[c]
            norm_B_sq += (rho_TB[r][c] * rho_TB[r][c]) / denom
            norm_Z_sq += (rho[r][c] * rho[r][c]) / denom

    assert norm_B_sq == norm_Z_sq
    # Also cross-check against Tr(M (I_X \otimes D^{1/2}) M (I_X \otimes D^{1/2}))
    P = mat_kron(mat_eye(dX), D_half)
    tr_MPMP = mat_trace(mat_mul(mat_mul(M, P), mat_mul(M, P)))
    assert tr_MPMP == norm_Z_sq
    assert norm_Z_sq <= Q(dX)
    # In fact, here M <= I_8 (eigenvalues 0, 1), so ||Z||_2^2 <= 1 < 2
    assert norm_Z_sq < Q(dX)

    return {
        "dX": dX,
        "dA": dA,
        "dB": dB,
        "rank_rho": rk_rho,
        "norm_B_sq": str(norm_B_sq),
        "norm_Z_sq": str(norm_Z_sq),
        "bound_dX": dX,
        "strict_gap": str(Q(dX) - norm_Z_sq),
    }


def cert_2_exact_equality_quantum_and_classical():
    """Cert 2: Exact saturation certificates for Theorems 1, 2, 3:
    (a) Quantum register dX=2 with non-flat rho_A = diag(3/4, 1/4) and rho_B = I_2/2.
    (b) Quantum register dX=3 with rho_A = 1 and rho_B = I_3/3.
    (c) Classical perfect-square register dC=4 (m=2) via the uniform 4-Bell ensemble.
    """
    # (a) Quantum dX=2, dA=2, dB=2: rho_{XAB} = rho_A \otimes |\Phi_2^+><\Phi_2^+|_{XB}
    # Index order: (x, i, j) in {0,1}^3
    pA = [Q(3, 4), Q(1, 4)]
    pB = [Q(1, 2), Q(1, 2)]
    D_mat = mat_kron(mat_diag(pA), mat_diag(pB))
    IX_D = mat_kron(mat_eye(2), D_mat)
    # Projector Pi = I_A \otimes |\Phi_2^+><\Phi_2^+|_{XB}
    Pi = mat_zeros(8, 8)
    half = Q(1, 2)
    for i in range(2):
        for x in range(2):
            for xp in range(2):
                r = x * 4 + i * 2 + x
                c = xp * 4 + i * 2 + xp
                Pi[r][c] = half
    assert mat_eq(mat_mul(Pi, Pi), Pi)
    assert mat_eq(partial_trace_X(Pi, 2, 4), mat_scale(half, mat_eye(4)))
    # Separate commutation with I_X \otimes rho_A \otimes I_B and I_X \otimes I_A \otimes rho_B
    OpA = mat_kron(mat_eye(2), mat_kron(mat_diag(pA), mat_eye(2)))
    OpB = mat_kron(mat_eye(2), mat_kron(mat_eye(2), mat_diag(pB)))
    assert mat_eq(mat_mul(Pi, OpA), mat_mul(OpA, Pi))
    assert mat_eq(mat_mul(Pi, OpB), mat_mul(OpB, Pi))
    # (dX * Pi^{T_B})^2 = I_8
    Pi_TB = partial_transpose_B(Pi, 2, 2, 2)
    U_inv = mat_scale(Q(2), Pi_TB)
    assert mat_eq(mat_mul(U_inv, U_inv), mat_eye(8))

    rho_q2 = mat_mul(mat_scale(Q(2), Pi), IX_D)
    ok_q2, rk_q2 = exact_psd_rank(rho_q2)
    assert ok_q2 and rk_q2 == 2
    assert mat_trace(rho_q2) == ONE
    assert mat_eq(partial_trace_X(rho_q2, 2, 4), D_mat)
    rho_q2_TB = partial_transpose_B(rho_q2, 2, 2, 2)
    # Exact |rho_q2^{T_B}| = I_X \otimes D
    assert mat_eq(mat_mul(rho_q2_TB, rho_q2_TB), mat_mul(IX_D, IX_D))
    assert mat_trace(IX_D) == Q(2)
    # Exact Schatten-2 saturation: ||rho^{T_B}||_2^2 == dX * ||rho_A||_2^2 * ||rho_B||_2^2
    frob_sq_q2 = mat_frob_sq(rho_q2_TB)
    rhs_frob_sq_q2 = Q(2) * (pA[0]**2 + pA[1]**2) * (pB[0]**2 + pB[1]**2)
    assert frob_sq_q2 == rhs_frob_sq_q2

    # (b) Quantum dX=3, dA=1, dB=3: |\Phi_3^+><\Phi_3^+|_{XB}
    Pi3 = mat_zeros(9, 9)
    third = Q(1, 3)
    for x in range(3):
        for xp in range(3):
            Pi3[x * 3 + x][xp * 3 + xp] = third
    assert mat_eq(mat_mul(Pi3, Pi3), Pi3)
    assert mat_eq(partial_trace_X(Pi3, 3, 3), mat_scale(third, mat_eye(3)))
    U3 = mat_scale(Q(3), partial_transpose_B(Pi3, 3, 1, 3))
    assert mat_eq(mat_mul(U3, U3), mat_eye(9))
    # rho_q3 = Pi3, |rho_q3^{T_B}| = (1/3) I_9, Tr = 3
    rho_q3_TB = partial_transpose_B(Pi3, 3, 1, 3)
    abs_q3 = mat_scale(third, mat_eye(9))
    assert mat_eq(mat_mul(rho_q3_TB, rho_q3_TB), mat_mul(abs_q3, abs_q3))
    assert mat_trace(abs_q3) == Q(3)

    # (c) Classical dC=4 (m=2): uniform Weyl-Bell ensemble on C^2 \otimes C^2
    bells = [
        [ONE, ZERO, ZERO, ONE],     # |00> + |11>
        [ONE, ZERO, ZERO, -ONE],    # |00> - |11>
        [ZERO, ONE, ONE, ZERO],     # |01> + |10>
        [ZERO, ONE, -ONE, ZERO],    # |01> - |10>
    ]
    Pi_list = []
    sum_Pi = mat_zeros(4, 4)
    total_abs_trace = ZERO
    for v in bells:
        P = [[half * v[r] * v[c] for c in range(4)] for r in range(4)]
        assert mat_eq(mat_mul(P, P), P)
        P_TB = partial_transpose_B(P, 1, 2, 2)
        U_c = mat_scale(Q(2), P_TB)
        assert mat_eq(mat_mul(U_c, U_c), mat_eye(4))
        # Each block is (1/4) P; |(1/4) P^{T_B}| = (1/8) I_4, trace = 1/2
        block_TB = mat_scale(Q(1, 4), P_TB)
        abs_block = mat_scale(Q(1, 8), mat_eye(4))
        assert mat_eq(mat_mul(block_TB, block_TB), mat_mul(abs_block, abs_block))
        total_abs_trace += mat_trace(abs_block)
        sum_Pi = mat_add(sum_Pi, P)
        Pi_list.append(P)
    assert mat_eq(sum_Pi, mat_eye(4))
    assert total_abs_trace == Q(2)

    return {
        "quantum_dX2_trace_norm": "2",
        "quantum_dX2_frob_sq": str(frob_sq_q2),
        "quantum_dX3_trace_norm": "3",
        "classical_dC4_trace_norm": str(total_abs_trace),
    }


def cert_3_schatten_p_phase_transition():
    r"""Cert 3: Exact rational verification of the symmetric/antisymmetric
    classical-qubit family (Theorem 2):
      rho_{CAB}^{(d)} = (1/d^2) (|0><0| \otimes P_asym + |1><1| \otimes P_sym).
    Verifies exact partial-transpose spectrum and strict p > 2 violations over Q.
    """
    results = {}
    for d in [2, 3, 4]:
        d2 = d * d
        # Build swap operator F on C^d \otimes C^d
        F = mat_zeros(d2, d2)
        for i in range(d):
            for j in range(d):
                F[i * d + j][j * d + i] = ONE
        I_d2 = mat_eye(d2)
        half = Q(1, 2)
        P_sym = mat_scale(half, mat_add(I_d2, F))
        P_asym = mat_scale(half, mat_sub(I_d2, F))
        assert mat_eq(mat_mul(P_sym, P_sym), P_sym)
        assert mat_eq(mat_mul(P_asym, P_asym), P_asym)
        assert mat_eq(mat_add(P_sym, P_asym), I_d2)

        inv_d2 = Q(1, d2)
        B0 = mat_scale(inv_d2, P_asym)
        B1 = mat_scale(inv_d2, P_sym)
        ok0, rk0 = exact_psd_rank(B0)
        ok1, rk1 = exact_psd_rank(B1)
        assert ok0 and rk0 == d * (d - 1) // 2
        assert ok1 and rk1 == d * (d + 1) // 2
        assert mat_eq(mat_add(B0, B1), mat_scale(inv_d2, I_d2))

        # Exact partial transposes:
        # B0^{T_B} = (1/(2 d^2)) (I - d |\Phi^+><\Phi^+|)
        # B1^{T_B} = (1/(2 d^2)) (I + d |\Phi^+><\Phi^+|)
        Phi = mat_zeros(d2, d2)
        inv_d = Q(1, d)
        for i in range(d):
            for j in range(d):
                Phi[i * d + i][j * d + j] = inv_d
        assert mat_eq(mat_mul(Phi, Phi), Phi)

        B0_TB = partial_transpose_B(B0, 1, d, d)
        B1_TB = partial_transpose_B(B1, 1, d, d)
        exp_B0_TB = mat_scale(Q(1, 2 * d2), mat_sub(I_d2, mat_scale(Q(d), Phi)))
        exp_B1_TB = mat_scale(Q(1, 2 * d2), mat_add(I_d2, mat_scale(Q(d), Phi)))
        assert mat_eq(B0_TB, exp_B0_TB)
        assert mat_eq(B1_TB, exp_B1_TB)

        # Exact rational |B0^{T_B}| = (1/(2 d^2)) ( (I - Phi) + (d - 1) Phi )
        # Exact rational |B1^{T_B}| = (1/(2 d^2)) ( (I - Phi) + (d + 1) Phi )
        abs_B0_TB = mat_scale(Q(1, 2 * d2), mat_add(mat_sub(I_d2, Phi), mat_scale(Q(d - 1), Phi)))
        abs_B1_TB = mat_scale(Q(1, 2 * d2), mat_add(mat_sub(I_d2, Phi), mat_scale(Q(d + 1), Phi)))
        assert exact_psd_rank(abs_B0_TB)[0]
        assert exact_psd_rank(abs_B1_TB)[0]
        assert mat_eq(mat_mul(abs_B0_TB, abs_B0_TB), mat_mul(B0_TB, B0_TB))
        assert mat_eq(mat_mul(abs_B1_TB, abs_B1_TB), mat_mul(B1_TB, B1_TB))
        tn = mat_trace(abs_B0_TB) + mat_trace(abs_B1_TB)
        assert tn == ONE + Q(d - 1, d2)
        results[f"d={d}_trace_norm"] = str(tn)

    # Exact rational strict violations of ||rho^{T_B}||_p^p <= 2 * ||rho_A||_p^p * ||rho_B||_p^p
    # Formula from exact spectrum:
    #   LHS(d, p) = ((2*d^2 - 2) + (d - 1)^p + (d + 1)^p) / (2*d^2)^p
    #   RHS(d, p) = 2 * d^2 * (1 / d^2)^p = (2 * d^2 * 2^p) / (2*d^2)^p
    violations = {}
    for d, p in [(2, 6), (4, 4), (8, 3)]:
        d2 = d * d
        lhs_num = (2 * d2 - 2) + (d - 1) ** p + (d + 1) ** p
        rhs_num = 2 * d2 * (2 ** p)
        assert lhs_num > rhs_num
        ratio = Q(lhs_num, rhs_num)
        violations[f"d={d}_p={p}"] = {
            "lhs_num": lhs_num,
            "rhs_num": rhs_num,
            "ratio_p_power": str(ratio),
        }
    results["strict_p_gt_2_violations"] = violations
    return results


def cert_4_separable_locking_d4():
    """Cert 4: Explicit 100% rational 64x64 separable-marginal locking state
    (dX=2, dA=4, dB=8 = 2*4) using the rational 4x4 Sylvester-Hadamard matrix H_2.
    Verifies rho_{XAB} >= 0, separable marginal rho_{AB}, I_max^prod = log_2(4) = 2,
    and exact rational |rho_{XAB}^{T_B}| with Tr(|rho_{XAB}^{T_B}|) = 3 > 2 = dX.
    """
    d = 4
    dX, dA, dB = 2, d, 2 * d  # total dim = 64
    D = dX * dA * dB
    H = sylvester_hadamard_4()

    # Basis index: (x, i, b0, b1) with x in {0,1}, i in {0..3}, b0 in {0,1}, b1 in {0..3}
    # B index is b = b0 * d + b1 in {0..7}.
    def idx(x, i, b0, b1):
        return x * (dA * dB) + i * dB + (b0 * d + b1)

    rho = mat_zeros(D, D)
    c_diag = Q(1, 2 * d)  # 1/8
    for i in range(d):
        rho[idx(0, i, 0, i)][idx(0, i, 0, i)] = c_diag
        rho[idx(1, i, 1, i)][idx(1, i, 1, i)] = c_diag
        for j in range(d):
            val = c_diag * H[i][j]
            rho[idx(0, i, 0, i)][idx(1, j, 1, j)] = val
            rho[idx(1, j, 1, j)][idx(0, i, 0, i)] = val

    ok_rho, rk_rho = exact_psd_rank(rho)
    assert ok_rho and rk_rho == d
    assert mat_trace(rho) == ONE

    # Marginal rho_{AB} = Tr_X(rho): classical-classical separable diagonal matrix
    rho_AB = partial_trace_X(rho, dX, dA * dB)
    expected_AB = mat_zeros(dA * dB, dA * dB)
    for b0 in range(2):
        for i in range(d):
            pos = i * dB + (b0 * d + i)
            expected_AB[pos][pos] = Q(1, 2 * d)
    assert mat_eq(rho_AB, expected_AB)

    # Exact D_max bound: rho_{AB} <= 4 * (I_4/4 \otimes I_8/8) = (1/8) I_32
    sigma_A = mat_scale(Q(1, dA), mat_eye(dA))
    tau_B = mat_scale(Q(1, dB), mat_eye(dB))
    prod_state = mat_kron(sigma_A, tau_B)
    ok_dmax, _ = exact_psd_rank(mat_sub(mat_scale(Q(d), prod_state), rho_AB))
    assert ok_dmax

    # Exact partial transpose across XA : B
    rho_TB = partial_transpose_B(rho, dX, dA, dB)

    # Construct the exact rational modulus S = |rho_TB| explicitly:
    # - On the 8 diagonal basis states (x=b0, i=b1): eigenvalue = 1/8 (positive), so S = 1/8.
    # - On the 32 off-diagonal basis states (x!=b0, arbitrary i, b1):
    #   rho_TB maps |1,j,0,i> <-> (H[i][j]/8) |0,i,1,j>, with |H[i][j]| = 1/2,
    #   so (rho_TB)^2 is diagonal with entry (1/8 * 1/2)^2 = 1/256 = (1/16)^2 on all 32 states!
    #   Hence S = (1/16) on all 32 states (x!=b0) and 0 on the remaining 24 states (x=b0, i!=b1).
    S = mat_zeros(D, D)
    for x in range(2):
        for i in range(d):
            for b0 in range(2):
                for b1 in range(d):
                    k = idx(x, i, b0, b1)
                    if x == b0 and i == b1:
                        S[k][k] = Q(1, 8)
                    elif x != b0:
                        S[k][k] = Q(1, 16)

    ok_S, rk_S = exact_psd_rank(S)
    assert ok_S and rk_S == 40
    assert mat_eq(mat_mul(S, S), mat_mul(rho_TB, rho_TB))
    tr_norm = mat_trace(S)
    assert tr_norm == Q(3)  # 8*(1/8) + 32*(1/16) = 1 + 2 = 3 = 1 + sqrt(4) > 2 = dX!
    # Also check master bound: 3 <= dX * sqrt(lambda) = 2 * sqrt(4) = 4
    assert tr_norm * tr_norm <= Q(dX * dX * d)

    return {
        "d": d,
        "dX": dX,
        "dA": dA,
        "dB": dB,
        "rank_rho": rk_rho,
        "rank_abs_rho_TB": rk_S,
        "trace_norm_exact": str(tr_norm),
        "no_locking_product_bound": dX,
        "dmax_lambda_exact": d,
        "master_bound_exact": dX * 2,
    }


def cert_5_dmax_correlated_nonproduct():
    """Cert 5: Exact rational verification of Theorem 1(1) on a non-product
    classically correlated state (dX=2, dA=2, dB=2) with lambda = 2.
    """
    dX, dA, dB = 2, 2, 2
    # Classical-correlated marginal rho_{AB} = (1/2)(|00><00| + |11><11|)
    # <= 2 * (I_2/2 \otimes I_2/2) = (1/2) I_4, so lambda = 2.
    # Take rho_{XAB} = (1/2)(|000><000| + |111><111| + |000><111| + |111><000|) (GHZ_3!)
    # Wait: Tr_X(GHZ_3) = (1/2)(|00><00| + |11><11|) (non-product, lambda=2!)
    # Exact partial transpose across XA : B of |GHZ_3><GHZ_3| has trace norm 2!
    rho = mat_zeros(8, 8)
    half = Q(1, 2)
    rho[0][0] = half
    rho[7][7] = half
    rho[0][7] = half
    rho[7][0] = half
    ok_rho, rk_rho = exact_psd_rank(rho)
    assert ok_rho and rk_rho == 1
    assert mat_trace(rho) == ONE

    rho_AB = partial_trace_X(rho, dX, 4)
    D_prod = mat_scale(Q(1, 4), mat_eye(4))
    lam = Q(2)
    ok_lam, _ = exact_psd_rank(mat_sub(mat_scale(lam, D_prod), rho_AB))
    assert ok_lam
    # Verify exact M = (I_X \otimes D_prod^{-1/2}) rho (I_X \otimes D_prod^{-1/2}) = 4 * rho
    M = mat_scale(Q(4), rho)
    # Check 0 <= M <= lam * dX * I_8 = 4 * I_8 (tight!)
    ok_M_bound, _ = exact_psd_rank(mat_sub(mat_scale(lam * Q(dX), mat_eye(8)), M))
    assert ok_M_bound
    # Check ||Z||_2^2 = Tr(M (I_X \otimes D^{1/2}) M (I_X \otimes D^{1/2})) = (1/4) Tr(M^2) = 4 = lam * dX
    P = mat_scale(Q(1, 2), mat_eye(8))
    norm_Z_sq = mat_trace(mat_mul(mat_mul(M, P), mat_mul(M, P)))
    assert norm_Z_sq == lam * Q(dX)

    # Exact partial transpose of GHZ_3 across XA : B:
    # |000><111|^{T_B} = |001><110|, so eigenvalues are {1/2, 1/2, 1/2, -1/2}, trace norm = 2 <= 2*sqrt(2).
    rho_TB = partial_transpose_B(rho, dX, dA, dB)
    S = mat_zeros(8, 8)
    for k in [0, 1, 6, 7]:
        S[k][k] = half
    assert exact_psd_rank(S)[0]
    assert mat_eq(mat_mul(S, S), mat_mul(rho_TB, rho_TB))
    tn = mat_trace(S)
    assert tn == Q(2)
    assert tn * tn <= Q(dX * dX) * lam

    return {
        "state": "GHZ_3",
        "lambda": str(lam),
        "norm_Z_sq": str(norm_Z_sq),
        "trace_norm_exact": str(tn),
        "master_bound_sq": str(Q(dX * dX) * lam),
    }


def ast_audit_self():
    """Verify zero float literals, zero float/math/numpy calls, zero forbidden imports."""
    src = Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    float_consts = 0
    float_calls = 0
    forbidden_imports = 0
    banned_mods = {"math", "cmath", "numpy", "scipy", "mpmath", "decimal", "sympy"}
    banned_calls = {"float", "complex", "eval", "exec"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            float_consts += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in banned_mods:
                    forbidden_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in banned_mods:
                forbidden_imports += 1
    return (float_consts, float_calls, forbidden_imports)


def main():
    audit = ast_audit_self()
    assert audit == (0, 0, 0), f"AST audit failed: {audit}"
    certs = {
        "ast_audit": list(audit),
        "cert_1_master_proof_nonflat": cert_1_master_proof_nonflat(),
        "cert_2_exact_equality": cert_2_exact_equality_quantum_and_classical(),
        "cert_3_schatten_p_phase_transition": cert_3_schatten_p_phase_transition(),
        "cert_4_separable_locking_d4": cert_4_separable_locking_d4(),
        "cert_5_dmax_correlated_nonproduct": cert_5_dmax_correlated_nonproduct(),
    }
    out_path = Path(__file__).resolve().parent / "CERTIFICATES.json"
    out_path.write_text(json.dumps(certs, indent=2) + "\n", encoding="utf-8")
    print(f"AST_AUDIT={audit}")
    print("ZERO_FLOAT_ALL_PASS")
    print(json.dumps(certs, indent=2))


if __name__ == "__main__":
    main()
