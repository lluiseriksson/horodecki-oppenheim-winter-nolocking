"""High-precision mpmath numerical consistency suite (working precision dps = 60,
tolerance 1e-45) for:
  "Resolution of the Horodecki-Oppenheim-Winter No-Locking Conjecture
   for Logarithmic Negativity"

Author: Lluis Eriksson
License: MIT
"""

import mpmath as mp

mp.mp.dps = 60
TOL = mp.mpf("1e-45")


def sv_mp(A):
    """Singular values of an mpmath matrix."""
    n = A.rows
    is_herm = True
    for i in range(n):
        for j in range(i, n):
            if abs(A[i, j] - mp.conj(A[j, i])) > mp.mpf("1e-45"):
                is_herm = False
                break
        if not is_herm:
            break
    if is_herm:
        is_real = all(mp.im(A[i, j]) == 0 for i in range(n) for j in range(n))
        evals = mp.eigsy(A, eigvals_only=True) if is_real else mp.eighe(A, eigvals_only=True)
        return [abs(ev) for ev in evals]
    AHA = A.H * A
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


def check_1_nonflat():
    """Independently reconstruct Certificate 1 and check Theorem 1 & Theorem 2 (p in [1,2])
    and exact rational trace norm 22853/21125 at 60-digit working precision.
    """
    dX, dA, dB = 2, 2, 2
    pA = [mp.mpf(16) / 25, mp.mpf(9) / 25]
    pB = [mp.mpf(144) / 169, mp.mpf(25) / 169]
    sA = [mp.mpf(4) / 5, mp.mpf(3) / 5]
    sB = [mp.mpf(12) / 13, mp.mpf(5) / 13]
    u = [mp.mpf(2), mp.mpf(1), mp.mpf(2), mp.mpf(4)]
    U = mp.matrix([[((mp.mpf(1) if i == j else mp.mpf(0)) - mp.mpf(2) / 25 * u[i] * u[j])
                    for j in range(4)] for i in range(4)])
    M = mp.zeros(8, 8)
    for i in range(4):
        M[i, i] = mp.mpf("0.5")
        M[4 + i, 4 + i] = mp.mpf("0.5")
        for j in range(4):
            M[i, 4 + j] = mp.mpf("0.5") * U[i, j]
            M[4 + i, j] = mp.mpf("0.5") * U[j, i]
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
    exact_tn = mp.mpf(22853) / 21125
    assert abs(tn - exact_tn) < TOL
    return mp.nstr(tn, 50)


def check_2_equality_and_ghz():
    """Independently reconstruct Certificates 2 (quantum dX=2,3 and classical dC=4)
    and Certificate 5 (GHZ_3) in mpmath and verify trace norms and Schatten-p saturation.
    """
    # Cert 2(a): rho_A = diag(3/4, 1/4) otimes |Phi_2^+><Phi_2^+|_{XB}
    pA = [mp.mpf(3) / 4, mp.mpf(1) / 4]
    pB = [mp.mpf(1) / 2, mp.mpf(1) / 2]
    rho_q2 = mp.zeros(8, 8)
    for i in range(2):
        for x in range(2):
            for xp in range(2):
                rho_q2[x * 4 + i * 2 + x, xp * 4 + i * 2 + xp] = pA[i] / 2
    rho_q2_TB = pt_B_mp(rho_q2, 2, 2, 2)
    for p_str in ["1", "1.5", "2"]:
        p = mp.mpf(p_str)
        lhs = schatten_mp(rho_q2_TB, p)
        nA = mp.power(sum(mp.power(x, p) for x in pA), mp.mpf(1) / p)
        nB = mp.power(sum(mp.power(x, p) for x in pB), mp.mpf(1) / p)
        rhs = mp.power(mp.mpf(2), mp.mpf(1) / p) * nA * nB
        assert abs(lhs - rhs) < TOL

    # Cert 2(b): |Phi_3^+><Phi_3^+|_{XB}
    rho_q3 = mp.zeros(9, 9)
    for x in range(3):
        for xp in range(3):
            rho_q3[x * 3 + x, xp * 3 + xp] = mp.mpf(1) / 3
    tn_q3 = schatten_mp(pt_B_mp(rho_q3, 3, 1, 3), 1)
    assert abs(tn_q3 - 3) < TOL

    # Cert 2(c): Classical dC=4 uniform Bell ensemble
    bells = [
        [1, 0, 0, 1],
        [1, 0, 0, -1],
        [0, 1, 1, 0],
        [0, 1, -1, 0],
    ]
    tn_c4 = mp.mpf(0)
    for v in bells:
        blk = mp.matrix([[mp.mpf(v[r] * v[c]) / 8 for c in range(4)] for r in range(4)])
        tn_c4 += schatten_mp(pt_B_mp(blk, 1, 2, 2), 1)
    assert abs(tn_c4 - 2) < TOL

    # Cert 5: GHZ_3
    ghz = mp.zeros(8, 8)
    ghz[0, 0] = ghz[7, 7] = ghz[0, 7] = ghz[7, 0] = mp.mpf("0.5")
    tn_ghz = schatten_mp(pt_B_mp(ghz, 2, 2, 2), 1)
    assert abs(tn_ghz - 2) < TOL
    assert tn_ghz <= 2 * mp.sqrt(2) + TOL
    return {"q2_tn": "2", "q3_tn": mp.nstr(tn_q3, 50), "c4_tn": mp.nstr(tn_c4, 50), "ghz_tn": mp.nstr(tn_ghz, 50)}


def check_3_locking_dft():
    """Verify exact locking trace norm 1 + sqrt(d) for DFT unitaries at d=2,3,4,5
    and compare against Theorem 1(1) bound 2*sqrt(d) at 60-digit working precision.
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
        out[f"d={d}"] = mp.nstr(tn, 50)
    return out


def check_4_schatten_p_transition():
    """Verify exact Schatten-p phase transition at p = 2 on the symmetric/antisymmetric family."""
    for p_str in ["1", "1.5", "2"]:
        p = mp.mpf(p_str)
        for d in [2, 3, 4, 8, 16, 64]:
            num = mp.mpf(2 * d * d - 2) + mp.power(d - 1, p) + mp.power(d + 1, p)
            den = mp.mpf(2 * d * d) * mp.power(2, p)
            ratio = mp.power(num / den, mp.mpf(1) / p)
            assert ratio <= mp.mpf(1) + TOL
    tests = [("2.05", 10**20), ("2.5", 256), ("3", 8), ("4", 4), ("6", 2)]
    out = {}
    for p_str, d in tests:
        p = mp.mpf(p_str)
        num = mp.mpf(2 * d * d - 2) + mp.power(d - 1, p) + mp.power(d + 1, p)
        den = mp.mpf(2 * d * d) * mp.power(2, p)
        ratio = mp.power(num / den, mp.mpf(1) / p)
        assert ratio > mp.mpf(1) + mp.mpf("1e-3"), f"p={p_str}, d={d}: ratio={ratio}"
        out[f"p={p_str}_d={d}"] = mp.nstr(ratio, 50)
    return out


def check_5_infinite_dim_truncation():
    """Independently construct concrete finite-rank truncated operators R_N rho R_N
    for an infinite-dimensional thermal/geometric state and compute their partial-transpose
    trace norms directly via eigenvalue decomposition (not via the analytic formula).
    """
    r = mp.mpf("0.5")
    s = mp.mpf("0.6")
    vals = {}
    # (a) Concrete truncated matrices for rho_A = (1-r) sum r^i |i><i| otimes
    #     sum_{k>=0} (1-s^2) s^{2k} |Phi_2^+><Phi_2^+|_{X, {2k, 2k+1}}, truncated to
    #     K pairs (dA = 2K, dB = 2K, total dim = 2 * 2K * 2K = 8 K^2) for K = 1, 2, 3:
    for K in [1, 2, 3]:
        dA = 2 * K
        dB = 2 * K
        D = 2 * dA * dB
        rho_N = mp.zeros(D, D)
        for i in range(dA):
            wi = (1 - r) * mp.power(r, i)
            for k in range(K):
                wk = (1 - s * s) * mp.power(s, 2 * k)
                for x in range(2):
                    for xp in range(2):
                        r_idx = x * (dA * dB) + i * dB + (2 * k + x)
                        c_idx = xp * (dA * dB) + i * dB + (2 * k + xp)
                        rho_N[r_idx, c_idx] = wi * wk / 2
        tn_K = schatten_mp(pt_B_mp(rho_N, 2, dA, dB), 1)
        alpha_K = (1 - mp.power(r, dA)) * (1 - mp.power(s, dB))
        assert abs(tn_K - 2 * alpha_K) < TOL
        assert tn_K <= mp.mpf(2) + TOL
        vals[f"concrete_K={K}"] = mp.nstr(tn_K, 50)

    # (b) Non-commuting truncated state with dX=2, dA=2, dB=4 (distinct geometric eigenvalues)
    pA = [(1 - r) * mp.power(r, i) for i in range(2)]
    pB = [(1 - s) * mp.power(s, j) for j in range(4)]
    pA = [x / sum(pA) for x in pA]
    pB = [x / sum(pB) for x in pB]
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
    vals["noncomm_2x2x4"] = mp.nstr(tn_nc, 50)
    return vals


def main():
    r1 = check_1_nonflat()
    r2 = check_2_equality_and_ghz()
    r3 = check_3_locking_dft()
    r4 = check_4_schatten_p_transition()
    r5 = check_5_infinite_dim_truncation()
    print("HP_CHECK_1_NONFLAT:", r1)
    print("HP_CHECK_2_EQ_GHZ:", r2)
    print("HP_CHECK_3_LOCKING_DFT:", r3)
    print("HP_CHECK_4_SCHATTEN_P:", r4)
    print("HP_CHECK_5_INFDIM_TRUNC:", r5)
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
