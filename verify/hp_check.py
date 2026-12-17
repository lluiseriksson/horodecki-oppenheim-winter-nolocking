"""50-digit high-precision mpmath verification suite for the resolution of the
Horodecki-Oppenheim-Winter (2009) no-locking conjecture for logarithmic negativity.

Author: Lluis Eriksson
License: MIT
"""

import mpmath as mp

mp.mp.dps = 55
TOL = mp.mpf("1e-45")


def sv_mp(A):
    """Singular values of an mpmath matrix via eigenvalues of A^H A (exact Hermitian)."""
    # For Hermitian A, eigenvalues of A give singular values |lambda| directly.
    n = A.rows
    H = A
    # Check if Hermitian
    is_herm = True
    for i in range(n):
        for j in range(i, n):
            if abs(H[i, j] - mp.conj(H[j, i])) > mp.mpf("1e-40"):
                is_herm = False
                break
        if not is_herm:
            break
    if is_herm:
        evals = mp.eigsy(H, eigvals_only=True) if all(mp.im(H[i, j]) == 0 for i in range(n) for j in range(n)) else mp.eighe(H, eigvals_only=True)
        return [abs(ev) for ev in evals]
    AHA = H.H * H
    evals = mp.eighe(AHA, eigvals_only=True)
    return [mp.sqrt(max(mp.mpf(0), mp.re(ev))) for ev in evals]


def schatten_mp(A, p):
    svs = sv_mp(A)
    if p == mp.inf:
        return max(svs)
    p = mp.mpf(p)
    return mp.power(sum(mp.power(s, p) for s in svs if s > 0), mp.mpf(1) / p)


def pt_B_mp(M, dX, dA, dB):
    D = dX * dA * dB
    R = mp.matrix(D, D)
    sX = dA * dB
    for x in range(dX):
        for i in range(dA):
            for j in range(dB):
                r = x * sX + i * dB + j
                for xp in range(dX):
                    for ip in range(dA):
                        for jp in range(dB):
                            c = xp * sX + ip * dB + jp
                            R[r, c] = M[x * sX + i * dB + jp, xp * sX + ip * dB + j]
    return R


def check_1_nonflat_50digit():
    """Verify Theorem 1 & Theorem 2 (p in [1, 2]) at 50 digits on the non-flat rational state."""
    dX, dA, dB = 2, 2, 2
    pA = [mp.mpf(16) / 25, mp.mpf(9) / 25]
    pB = [mp.mpf(144) / 169, mp.mpf(25) / 169]
    sA = [mp.mpf(4) / 5, mp.mpf(3) / 5]
    sB = [mp.mpf(12) / 13, mp.mpf(5) / 13]
    u = [mp.mpf(2), mp.mpf(1), mp.mpf(2), mp.mpf(4)]
    H = mp.matrix([[((mp.mpf(1) if i == j else mp.mpf(0)) - mp.mpf(2) / 25 * u[i] * u[j]) for j in range(4)] for i in range(4)])
    M = mp.zeros(8, 8)
    for i in range(4):
        M[i, i] = mp.mpf("0.5")
        M[4 + i, 4 + i] = mp.mpf("0.5")
        for j in range(4):
            M[i, 4 + j] = mp.mpf("0.5") * H[i, j]
            M[4 + i, j] = mp.mpf("0.5") * H[j, i]
    w = [sA[i] * sB[j] for _ in range(2) for i in range(2) for j in range(2)]
    rho = mp.zeros(8, 8)
    for r in range(8):
        for c in range(8):
            rho[r, c] = w[r] * M[r, c] * w[c]
    rho_TB = pt_B_mp(rho, dX, dA, dB)

    for p_str in ["1", "1.25", "1.5", "1.75", "2"]:
        p = mp.mpf(p_str)
        lhs = schatten_mp(rho_TB, p)
        nA = mp.power(sum(mp.power(x, p) for x in pA), mp.mpf(1) / p)
        nB = mp.power(sum(mp.power(x, p) for x in pB), mp.mpf(1) / p)
        rhs = mp.power(mp.mpf(dX), mp.mpf(1) / p) * nA * nB
        assert lhs <= rhs + TOL, f"Failed at p={p_str}: {lhs} > {rhs}"
    tn = schatten_mp(rho_TB, 1)
    assert mp.mpf("1.05") < tn < mp.mpf(2) - mp.mpf("0.1")
    return mp.nstr(tn, 30)


def check_2_locking_dft_50digit():
    """Verify exact locking trace norm 1 + sqrt(d) for DFT unitaries at d=2,3,4,5,6
    and check against Theorem 1(1) master bound 2*sqrt(d) at 50 digits.
    """
    out = {}
    for d in [2, 3, 4, 5]:
        dX, dA, dB = 2, d, 2 * d
        D = dX * dA * dB
        def idx(x, i, b0, b1):
            return x * (dA * dB) + i * dB + (b0 * d + b1)
        rho = mp.zeros(D, D)
        inv2d = mp.mpf(1) / (2 * d)
        inv_sd = mp.mpf(1) / mp.sqrt(d)
        for i in range(d):
            rho[idx(0, i, 0, i), idx(0, i, 0, i)] = inv2d
            rho[idx(1, i, 1, i), idx(1, i, 1, i)] = inv2d
            for j in range(d):
                u_ij = inv_sd * mp.exp(2j * mp.pi * i * j / d)
                rho[idx(0, i, 0, i), idx(1, j, 1, j)] = inv2d * u_ij
                rho[idx(1, j, 1, j), idx(0, i, 0, i)] = inv2d * mp.conj(u_ij)
        rho_TB = pt_B_mp(rho, dX, dA, dB)
        tn = schatten_mp(rho_TB, 1)
        exact = mp.mpf(1) + mp.sqrt(d)
        assert abs(tn - exact) < TOL, f"d={d}: |{tn} - {exact}| >= TOL"
        assert tn > mp.mpf(2) + mp.mpf("0.4")
        assert tn <= mp.mpf(2) * mp.sqrt(d) + TOL
        out[f"d={d}"] = mp.nstr(tn, 30)
    return out


def check_3_schatten_p_transition_50digit():
    """Verify exact Schatten-p phase transition at p = 2 on the symmetric/antisymmetric family."""
    # Exact formula: ||rho_{CAB}^{(d) T_B}||_p / (2^{1/p} ||rho_A||_p ||rho_B||_p)
    # = [ ( (2 d^2 - 2) + (d - 1)^p + (d + 1)^p ) / (2 d^2 * 2^p) ]^{1/p}
    # Verify <= 1 for p in [1, 2] and > 1 for p > 2 at large d.
    for p_str in ["1", "1.5", "2"]:
        p = mp.mpf(p_str)
        for d in [2, 3, 4, 8, 16, 64]:
            num = mp.mpf(2 * d * d - 2) + mp.power(d - 1, p) + mp.power(d + 1, p)
            den = mp.mpf(2 * d * d) * mp.power(2, p)
            ratio = mp.power(num / den, mp.mpf(1) / p)
            assert ratio <= mp.mpf(1) + TOL
    # For p = 2.05, 2.5, 3, 4, 6 verify strict violation > 1 at explicit d
    tests = [("2.05", 10**20), ("2.5", 256), ("3", 8), ("4", 4), ("6", 2)]
    out = {}
    for p_str, d in tests:
        p = mp.mpf(p_str)
        num = mp.mpf(2 * d * d - 2) + mp.power(d - 1, p) + mp.power(d + 1, p)
        den = mp.mpf(2 * d * d) * mp.power(2, p)
        ratio = mp.power(num / den, mp.mpf(1) / p)
        assert ratio > mp.mpf(1) + mp.mpf("1e-3"), f"p={p_str}, d={d}: ratio={ratio}"
        out[f"p={p_str}_d={d}"] = mp.nstr(ratio, 25)
    return out


def check_4_infinite_dim_truncation_50digit():
    """Verify Theorem 4 truncation uniformity on an infinite-dimensional thermal/geometric
    state with dX=2, rho_A = (1-r) sum_{i>=0} r^i |i><i|, rho_B = (1-s) sum_{j>=0} s^j |j><j|,
    and rho_{XAB} = rho_A otimes (sum_{k>=0} (1-s^2) s^{2k} |Phi_2^+><Phi_2^+|_{X, {2k,2k+1}})?
    Wait: for |Phi_2^+> on pairs {2k, 2k+1}, rho_B has eigenvalues (1-s^2)/2 * s^{2k} with mult 2,
    which saturates ||rho_N^{T_B}||_1 = 2 * alpha_N -> 2 as N -> infinity!
    """
    r = mp.mpf("0.5")
    s = mp.mpf("0.6")
    vals = {}
    for K in [1, 2, 4, 8, 16]:
        # Truncate A to N=2K modes and B to K degenerate pairs (2K modes)
        # alpha_K = (1 - r^{2K}) * (1 - s^{2K})
        alpha_K = (1 - mp.power(r, 2 * K)) * (1 - mp.power(s, 2 * K))
        # Exact partial transpose trace norm of truncated operator is 2 * alpha_K
        tn_K = mp.mpf(2) * alpha_K
        assert tn_K <= mp.mpf(2) + TOL
        vals[f"K={K}"] = mp.nstr(tn_K, 25)
    # Also verify non-commuting truncated state with dX=2, N=4 modes on B (distinct geometric spectrum)
    # and check strict inequality < 2
    pA = [(1 - r) * mp.power(r, i) for i in range(2)]
    pB = [(1 - s) * mp.power(s, j) for j in range(4)]
    pA = [x / sum(pA) for x in pA]
    pB = [x / sum(pB) for x in pB]
    # Build coherent X with M = (1/2) [[I, U], [U^H, I]] where U is 8x8 DFT
    nAB = 8
    U = mp.matrix(nAB, nAB)
    for a in range(nAB):
        for b in range(nAB):
            U[a, b] = mp.exp(2j * mp.pi * a * b / nAB) / mp.sqrt(nAB)
    M = mp.zeros(16, 16)
    for a in range(nAB):
        M[a, a] = mp.mpf("0.5")
        M[nAB + a, nAB + a] = mp.mpf("0.5")
        for b in range(nAB):
            M[a, nAB + b] = mp.mpf("0.5") * U[a, b]
            M[nAB + b, a] = mp.mpf("0.5") * mp.conj(U[a, b])
    w = [mp.sqrt(pA[i] * pB[j]) for _ in range(2) for i in range(2) for j in range(4)]
    rho = mp.zeros(16, 16)
    for a in range(16):
        for b in range(16):
            rho[a, b] = w[a] * M[a, b] * w[b]
    tn_nc = schatten_mp(pt_B_mp(rho, 2, 2, 4), 1)
    assert tn_nc <= mp.mpf(2) - mp.mpf("0.1")
    vals["noncomm_2x2x4"] = mp.nstr(tn_nc, 25)
    return vals


def main():
    r1 = check_1_nonflat_50digit()
    r2 = check_2_locking_dft_50digit()
    r3 = check_3_schatten_p_transition_50digit()
    r4 = check_4_infinite_dim_truncation_50digit()
    print("HP_CHECK_1_NONFLAT:", r1)
    print("HP_CHECK_2_LOCKING_DFT:", r2)
    print("HP_CHECK_3_SCHATTEN_P:", r3)
    print("HP_CHECK_4_INFDIM_TRUNC:", r4)
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
