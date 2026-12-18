"""Zero-float exact and FLINT-Arb rigorous certification of CGLMP_d monogamy disproof (all d >= 3).

AST (0, 0, 0) invariant: zero float literals, zero float/complex builtins, zero numpy/scipy/math floats.
"""
import ast
import json
import os
from fractions import Fraction
from math import factorial
import sympy as sp
from flint import arb, acb, ctx

from witnesses import (
    W_D3_HOUSEHOLDER,
    W_D3_KGM9,
    W_D3_KGM9_SMALL,
    W_SMALL_D,
    BERNSTEIN_DEG5_COEFFS,
)

ctx.dps = 80  # > 256-bit Arb ball precision


def stage0_ast_audit():
    """Verify AST (0, 0, 0) on this script and witnesses.py."""
    base = os.path.dirname(os.path.abspath(__file__))
    forbidden_calls = {"float", "complex"}
    forbidden_mods = {"numpy", "scipy", "cmath"}
    for fname in ("verify_zero_float.py", "witnesses.py"):
        path = os.path.join(base, fname)
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=fname)
        float_lits = 0
        float_calls = 0
        float_imps = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
                float_lits += 1
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in forbidden_calls:
                    float_calls += 1
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden_mods:
                        float_imps += 1
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in forbidden_mods:
                    float_imps += 1
        assert (float_lits, float_calls, float_imps) == (0, 0, 0), (
            f"AST audit failed on {fname}: {(float_lits, float_calls, float_imps)}"
        )
    print("[Stage 0] AST (0, 0, 0) audit PASSED on verify_zero_float.py and witnesses.py")


def arb_frac(q):
    """Convert int or Fraction or SymPy Rational to exact Arb ball."""
    if isinstance(q, int):
        return arb(q)
    if isinstance(q, Fraction):
        return arb(q.numerator) / arb(q.denominator)
    if isinstance(q, sp.Rational):
        return arb(int(q.p)) / arb(int(q.q))
    raise TypeError(f"Unsupported exact type: {type(q)}")


def arb_is_spd(M):
    """Rigorous FLINT-Arb interval Cholesky test: returns True iff every pivot has lower() > 0."""
    n = len(M)
    L = [[arb(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = M[i][j]
            for k in range(j):
                s = s - L[i][k] * L[j][k]
            if i == j:
                if not (s.lower() > arb(0)):
                    return False
                L[i][j] = s.sqrt()
            else:
                L[i][j] = s / L[j][j]
    return True


def stage1_d3_householder():
    """Theorem 1(a): Exact Q(sqrt(3)) verification of d=3 Householder witness."""
    U = [
        [Fraction(1, 3) if i == j else Fraction(-2, 3) for j in range(3)]
        for i in range(3)
    ]
    for i in range(3):
        for j in range(3):
            dot = sum(U[i][k] * U[j][k] for k in range(3))
            assert dot == (Fraction(1) if i == j else Fraction(0))
            sq = sum(U[i][k] * U[k][j] for k in range(3))
            assert sq == (Fraction(1) if i == j else Fraction(0))

    w = [Fraction(v) for v in W_D3_HOUSEHOLDER]
    assert len(w) == 27
    norm2 = sum(v * v for v in w)
    assert norm2 == Fraction(352)

    for a in range(3):
        for b in range(3):
            for c in range(3):
                sw = sum(U[a][ap] * w[ap * 9 + c * 3 + b] for ap in range(3))
                assert sw == w[a * 9 + b * 3 + c], "S-symmetry failed"
                assert w[(2 - a) * 9 + (2 - b) * 3 + (2 - c)] == -w[a * 9 + b * 3 + c]

    a_ab = Fraction(0)
    b_ab = Fraction(0)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                w1 = w[a * 9 + b * 3 + c]
                for ap in range(3):
                    r = ap - a
                    if r == 0:
                        continue
                    bp = b + r
                    if 0 <= bp < 3:
                        w2 = w[ap * 9 + bp * 3 + c]
                        if abs(r) == 2:
                            a_ab += Fraction(2) * w1 * w2
                        else:
                            b_ab += Fraction(2, 3) * w1 * w2
    assert a_ab == Fraction(388)
    assert b_ab == Fraction(184)

    wt = [Fraction(0)] * 27
    for a in range(3):
        for b in range(3):
            for c in range(3):
                wt[a * 9 + b * 3 + c] = sum(U[a][ap] * w[ap * 9 + b * 3 + c] for ap in range(3))
    a_ac = Fraction(0)
    b_ac = Fraction(0)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                w1 = wt[a * 9 + b * 3 + c]
                for ap in range(3):
                    r = ap - a
                    if r == 0:
                        continue
                    cp = c + r
                    if 0 <= cp < 3:
                        w2 = wt[ap * 9 + b * 3 + cp]
                        if abs(r) == 2:
                            a_ac += Fraction(2) * w1 * w2
                        else:
                            b_ac += Fraction(2, 3) * w1 * w2
    assert a_ac == a_ab and b_ac == b_ab

    assert a_ab / norm2 == Fraction(97, 88)
    assert b_ab / norm2 == Fraction(46, 88)
    assert 3 * (46 ** 2) == 6348 and 79 ** 2 == 6241 and 6348 > 6241

    rho_AB = [[Fraction(0)] * 9 for _ in range(9)]
    rho_AC = [[Fraction(0)] * 9 for _ in range(9)]
    for a1 in range(3):
        for b1 in range(3):
            for a2 in range(3):
                for b2 in range(3):
                    rho_AB[a1 * 3 + b1][a2 * 3 + b2] = sum(
                        w[a1 * 9 + b1 * 3 + c] * w[a2 * 9 + b2 * 3 + c] for c in range(3)
                    ) / norm2
                    rho_AC[a1 * 3 + b1][a2 * 3 + b2] = sum(
                        w[a1 * 9 + b * 3 + b1] * w[a2 * 9 + b * 3 + b2] for b in range(3)
                    ) / norm2
    diff_exists = False
    for a1 in range(3):
        for c1 in range(3):
            for a2 in range(3):
                for c2 in range(3):
                    conj_val = sum(
                        U[a1][p] * rho_AB[p * 3 + c1][q * 3 + c2] * U[a2][q]
                        for p in range(3)
                        for q in range(3)
                    )
                    assert conj_val == rho_AC[a1 * 3 + c1][a2 * 3 + c2]
                    if rho_AB[a1 * 3 + c1][a2 * 3 + c2] != rho_AC[a1 * 3 + c1][a2 * 3 + c2]:
                        diff_exists = True
    assert diff_exists, "rho_AB and rho_AC must be distinct!"

    val_arb = (arb(97) + arb(46) * arb(3).sqrt()) / arb(88)
    assert val_arb > arb(2)

    # Stage 1b: Rigorous FLINT-Arb spectral enclosure for global 27D optimum (1/2)*lambda_max(H_3)
    s3_a = arb(3).sqrt()
    c1_a = arb(2) / s3_a
    B3_a = [[arb(0)] * 9 for _ in range(9)]
    for a1, b1, a2, b2, val_e in [
        (0, 0, 1, 1, c1_a), (1, 1, 2, 2, c1_a), (0, 0, 2, 2, arb(2)),
        (0, 1, 1, 2, c1_a), (1, 0, 2, 1, c1_a),
    ]:
        B3_a[3 * a1 + b1][3 * a2 + b2] = val_e
        B3_a[3 * a2 + b2][3 * a1 + b1] = val_e
    UH_a = [[(arb(1) if i == j else arb(0)) - arb(2) / arb(3) for j in range(3)] for i in range(3)]
    H3_half = [[arb(0)] * 27 for _ in range(27)]
    for a1 in range(3):
        for b1 in range(3):
            for c1_i in range(3):
                row = 9 * a1 + 3 * b1 + c1_i
                for a2 in range(3):
                    for b2 in range(3):
                        for c2_i in range(3):
                            col = 9 * a2 + 3 * b2 + c2_i
                            v_e = arb(0)
                            if c1_i == c2_i:
                                v_e += B3_a[3 * a1 + b1][3 * a2 + b2]
                            if b1 == b2:
                                s_e = arb(0)
                                for ap in range(3):
                                    for aq in range(3):
                                        s_e += UH_a[a1][ap] * B3_a[3 * ap + c1_i][3 * aq + c2_i] * UH_a[aq][a2]
                                v_e += s_e
                            H3_half[row][col] = v_e / arb(2)

    # Exact S-symmetric, R-antisymmetric integer trial vector certifying lower bound
    vH = [
        -4336535244, 727470888, 4849955340, -567344884, 658544076, -1072440038,
        840317964, -2367255810, -1861869720, 2474665524, -1152503040, 2004818688,
        -2447318812, 0, 2447318812, -2004818688, 1152503040, -2474665524,
        1861869720, 2367255810, -840317964, 1072440038, -658544076, 567344884,
        -4849955340, -727470888, 4336535244,
    ]
    for a in range(3):
        for b in range(3):
            for c in range(3):
                sv = sum(((3 if a == p else 0) - 2) * vH[9 * p + 3 * c + b] for p in range(3))
                assert sv == 3 * vH[9 * a + 3 * b + c]
                assert vH[9 * (2 - a) + 3 * (2 - b) + (2 - c)] == -vH[9 * a + 3 * b + c]
    denH = arb(sum(x * x for x in vH))
    rqH = sum(arb(vH[i]) * H3_half[i][j] * arb(vH[j]) for i in range(27) for j in range(27)) / denH
    muH_lo = arb(202081520998468) / arb(10 ** 14)
    muH_hi = arb(202081520998469) / arb(10 ** 14)
    assert rqH.lower() > muH_lo
    assert arb_is_spd([[(muH_hi if i == j else arb(0)) - H3_half[i][j] for j in range(27)] for i in range(27)])
    print(f"[Stage 1] Theorem 1(a) d=3 Householder PASSED: exact (97 + 46*sqrt(3))/88 = {val_arb.str(20)} > 2; global 27D opt in [2.02081520998468, 2.02081520998469]")
    return {
        "exact_num_rat": 97,
        "exact_num_s3": 46,
        "exact_den": 88,
        "norm2": 352,
        "val_str": val_arb.str(52),
        "opt_lo": "2.02081520998468",
        "opt_hi": "2.02081520998469",
    }


def stage2_d3_kgm12():
    """Theorem 1(b): Exact Q(sqrt(3), i) verification of d=3 KGM 12-angle 9-state witness."""
    pi = sp.pi
    w3 = sp.Rational(-1, 2) + sp.I * sp.sqrt(3) / 2
    from sympy.physics.quantum import TensorProduct

    def build_B_sym(phi1, phi2, vp1, vp2):
        A_p = []
        for phi in (phi1, phi2):
            projs = []
            for k in range(3):
                v = sp.Matrix([sp.expand_complex(sp.exp(sp.I * phi[j])) * (w3 ** (j * k)) / sp.sqrt(3) for j in range(3)])
                projs.append(sp.expand(v * v.H))
            assert sp.simplify(sp.expand(sum(projs, sp.zeros(3, 3)) - sp.eye(3))) == sp.zeros(3, 3)
            for k1 in range(3):
                for k2 in range(3):
                    prod = sp.simplify(sp.expand(projs[k1] * projs[k2]))
                    assert sp.simplify(prod - (projs[k1] if k1 == k2 else sp.zeros(3, 3))) == sp.zeros(3, 3)
            A_p.append(projs)
        B_p = []
        for vp in (vp1, vp2):
            projs = []
            for l in range(3):
                v = sp.Matrix([sp.expand_complex(sp.exp(sp.I * vp[j])) * (w3 ** (-j * l)) / sp.sqrt(3) for j in range(3)])
                projs.append(sp.expand(v * v.H))
            assert sp.simplify(sp.expand(sum(projs, sp.zeros(3, 3)) - sp.eye(3))) == sp.zeros(3, 3)
            B_p.append(projs)
        B = sp.zeros(9, 9)
        for a in range(3):
            B += TensorProduct(A_p[0][a], B_p[0][a])
            B += TensorProduct(A_p[1][a], B_p[0][(a + 1) % 3])
            B += TensorProduct(A_p[1][a], B_p[1][a])
            B += TensorProduct(A_p[0][a], B_p[1][a])
            B -= TensorProduct(A_p[0][a], B_p[0][(a + 1) % 3])
            B -= TensorProduct(A_p[1][a], B_p[0][a])
            B -= TensorProduct(A_p[1][a], B_p[1][(a + 1) % 3])
            B -= TensorProduct(A_p[0][a], B_p[1][(a - 1) % 3])
        return sp.simplify(B)

    v1c = [sp.Integer(0), pi / 6, pi / 3]
    v2c = [sp.Integer(0), -pi / 6, -pi / 3]
    B_can = build_B_sym([sp.Integer(0), sp.Integer(0), sp.Integer(0)], [sp.Integer(0), pi / 3, 2 * pi / 3], v1c, v2c)
    B_kgm = build_B_sym([sp.Integer(0), 4 * pi / 3, pi / 3], [sp.Integer(0), sp.Integer(0), pi / 3], v1c, v2c)

    M_AB = sp.zeros(9, 9)
    M_AC = sp.zeros(9, 9)
    for b in range(3):
        for c in range(3):
            a = (b + c) % 3
            col = b * 3 + c
            for bp in range(3):
                ap = (bp + c) % 3
                M_AB[bp * 3 + c, col] = B_can[ap * 3 + bp, a * 3 + b]
            for cp in range(3):
                ap = (b + cp) % 3
                M_AC[b * 3 + cp, col] = B_kgm[ap * 3 + cp, a * 3 + c]

    D = sp.diag(1, -sp.I, 1, 1, -sp.I, 1, 1, -sp.I, 1)
    M_AB_g = sp.simplify(D.H * M_AB * D)
    M_AC_g = sp.simplify(D.H * M_AC * D)

    expected_edges = {(0, 1): 1, (0, 2): 1, (3, 5): -1, (4, 5): -1, (6, 7): 1, (6, 8): -2, (7, 8): -1}
    for i in range(9):
        for j in range(9):
            key = (i, j) if i < j else (j, i)
            exp_v = expected_edges.get(key, 0) if i != j else 0
            assert sp.simplify(M_AC_g[i, j] - exp_v) == 0, f"M_AC_g[{i},{j}]={M_AC_g[i,j]} != {exp_v}"

    w9 = sp.Matrix(W_D3_KGM9)
    n9 = int((w9.T * w9)[0])
    assert n9 == 429
    ab9 = sp.simplify((w9.T * M_AB_g * w9)[0] / n9)
    ac9 = sp.simplify((w9.T * M_AC_g * w9)[0] / n9)
    assert sp.simplify(ab9 - (sp.Integer(144) + 84 * sp.sqrt(3)) / 143) == 0
    assert ac9 == sp.Rational(288, 143)
    assert 3 * (84 ** 2) == 21168 and 142 ** 2 == 20164 and 21168 > 20164
    assert 288 > 2 * 143

    ws = sp.Matrix(W_D3_KGM9_SMALL)
    ns = int((ws.T * ws)[0])
    assert ns == 229
    abs_ = sp.simplify((ws.T * M_AB_g * ws)[0] / ns)
    acs_ = sp.simplify((ws.T * M_AC_g * ws)[0] / ns)
    assert sp.simplify(abs_ - (sp.Integer(216) + 140 * sp.sqrt(3)) / 229) == 0
    assert acs_ == sp.Rational(460, 229)
    assert 3 * (140 ** 2) == 58800 and 242 ** 2 == 58564 and 58800 > 58564

    ab9_arb = (arb(144) + arb(84) * arb(3).sqrt()) / arb(143)
    ac9_arb = arb(288) / arb(143)

    # Stage 2b: Rigorous FLINT-Arb minimax spectral enclosure on the 9D modular sector V_3
    s3_a = arb(3).sqrt()
    c1_a = arb(2) / s3_a
    B3_a = [[arb(0)] * 9 for _ in range(9)]
    for a1, b1, a2, b2, val_e in [
        (0, 0, 1, 1, c1_a), (1, 1, 2, 2, c1_a), (0, 0, 2, 2, arb(2)),
        (0, 1, 1, 2, c1_a), (1, 0, 2, 1, c1_a),
    ]:
        B3_a[3 * a1 + b1][3 * a2 + b2] = val_e
        B3_a[3 * a2 + b2][3 * a1 + b1] = val_e
    MAB_a = [[arb(0)] * 9 for _ in range(9)]
    for b1 in range(3):
        for c1_i in range(3):
            a1 = (b1 + c1_i) % 3
            for b2 in range(3):
                for c2_i in range(3):
                    a2 = (b2 + c2_i) % 3
                    if c1_i == c2_i:
                        MAB_a[3 * b1 + c1_i][3 * b2 + c2_i] = B3_a[3 * a1 + b1][3 * a2 + b2]
    MAC_a = [[arb(0)] * 9 for _ in range(9)]
    for u_i, v_i, val_e in [(0, 1, 1), (0, 2, 1), (3, 5, -1), (4, 5, -1), (6, 7, 1), (6, 8, -2), (7, 8, -1)]:
        MAC_a[u_i][v_i] = arb(val_e)
        MAC_a[v_i][u_i] = arb(val_e)
    vK = [
        -42149655704265, -13757028305602, -11186877788113,
        -32758148548617, -9745133774547, 23047108492007,
        -58864872114670, -27464195593578, 44614079777872,
    ]
    denK = arb(sum(x * x for x in vK))
    rqK_AB = sum(arb(vK[i]) * MAB_a[i][j] * arb(vK[j]) for i in range(9) for j in range(9)) / denK
    rqK_AC = sum(arb(vK[i]) * MAC_a[i][j] * arb(vK[j]) for i in range(9) for j in range(9)) / denK
    muK_lo = arb(202506503772190) / arb(10 ** 14)
    muK_hi = arb(202506503772192) / arb(10 ** 14)
    t_star = arb(46253048307383) / arb(10 ** 14)
    assert rqK_AB.lower() > muK_lo and rqK_AC.lower() > muK_lo
    assert arb_is_spd([
        [(muK_hi if i == j else arb(0)) - (t_star * MAB_a[i][j] + (arb(1) - t_star) * MAC_a[i][j]) for j in range(9)]
        for i in range(9)
    ])
    print(f"[Stage 2] Theorem 1(b) d=3 KGM-12angle PASSED: <AB>={ab9_arb.str(20)}, <AC>=288/143={ac9_arb.str(20)}; 9D sector opt in [2.02506503772190, 2.02506503772192]")
    return {
        "w9_norm2": 429,
        "w9_ab_str": ab9_arb.str(52),
        "w9_ac_str": ac9_arb.str(52),
        "ws_norm2": 229,
        "opt_lo": "2.02506503772190",
        "opt_hi": "2.02506503772192",
        "t_star": "0.46253048307383",
    }


def stage3_raw_projector_and_lhv_checks():
    """Verify raw Fourier projector formulas for B_d^can and B_d^opp in Arb (d=2..6) + exact LHV bound = 2 (d=2..4)."""
    for d in (2, 3, 4):
        for s1, s2 in ((0, 0), (1, -1), (-1, 1)):
            best_lhv = Fraction(-1000)
            for a1 in range(d):
                for a2 in range(d):
                    a1p = (a1 + s1) % d
                    a2p = (a2 + s2) % d
                    for b1 in range(d):
                        for b2 in range(d):
                            val = Fraction(0)
                            for k in range(d // 2):
                                w = Fraction(1) - Fraction(2 * k, d - 1)
                                if (a1p - b1) % d == k:
                                    val += w
                                if (b1 - a2p) % d == (k + 1) % d:
                                    val += w
                                if (a2p - b2) % d == k:
                                    val += w
                                if (b2 - a1p) % d == k:
                                    val += w
                                if (a1p - b1) % d == (-k - 1) % d:
                                    val -= w
                                if (b1 - a2p) % d == (-k) % d:
                                    val -= w
                                if (a2p - b2) % d == (-k - 1) % d:
                                    val -= w
                                if (b2 - a1p) % d == (-k - 1) % d:
                                    val -= w
                            if val > best_lhv:
                                best_lhv = val
            assert best_lhv == Fraction(2), f"LHV bound failed for d={d}, shifts={(s1,s2)}: {best_lhv}"

    pi_a = arb.pi()
    tol = arb(10) ** (-60)
    for d in (2, 3, 4, 5, 6):
        alphas = [Fraction(0), Fraction(1, 2)]
        betas = [Fraction(1, 4), Fraction(-1, 4)]
        A_p = []
        for x in range(2):
            projs = []
            for k in range(d):
                vec = [
                    (acb(0, 2) * pi_a * arb(j) * (arb(k) + arb_frac(alphas[x])) / arb(d)).exp() / arb(d).sqrt()
                    for j in range(d)
                ]
                projs.append([[vec[r] * vec[c].conjugate() for c in range(d)] for r in range(d)])
            A_p.append(projs)
        B_p = []
        for y in range(2):
            projs = []
            for l in range(d):
                vec = [
                    (acb(0, 2) * pi_a * arb(j) * (arb(-l) + arb_frac(betas[y])) / arb(d)).exp() / arb(d).sqrt()
                    for j in range(d)
                ]
                projs.append([[vec[r] * vec[c].conjugate() for c in range(d)] for r in range(d)])
            B_p.append(projs)

        def build_op_acb(A_list, B_list):
            M = [[acb(0) for _ in range(d * d)] for _ in range(d * d)]
            for k in range(d // 2):
                w = arb_frac(Fraction(1) - Fraction(2 * k, d - 1))
                pairs = [
                    (0, 0, -k, 1),
                    (1, 0, k + 1, 1),
                    (1, 1, -k, 1),
                    (0, 1, k, 1),
                    (0, 0, k + 1, -1),
                    (1, 0, -k, -1),
                    (1, 1, k + 1, -1),
                    (0, 1, -k - 1, -1),
                ]
                for x, y, sh, sgn in pairs:
                    coeff = w * arb(sgn)
                    for a in range(d):
                        b_out = (a + sh) % d
                        Pa = A_list[x][a]
                        Pb = B_list[y][b_out]
                        for jp in range(d):
                            for j in range(d):
                                pa_v = Pa[jp][j]
                                for kp in range(d):
                                    for kv in range(d):
                                        M[jp * d + kp][j * d + kv] += coeff * pa_v * Pb[kp][kv]
            return M

        # Operational outcome relabeling A_1' = (A_1 + 1) mod d, A_2' = (A_2 - 1) mod d:
        # {A_1' = a} <=> {A_1 = a - 1 mod d} => Pi'_{1,a} = Pi_{1,(a-1) mod d},
        # {A_2' = a} <=> {A_2 = a + 1 mod d} => Pi'_{2,a} = Pi_{2,(a+1) mod d}.
        A_opp = [[A_p[0][(a - 1) % d] for a in range(d)], [A_p[1][(a + 1) % d] for a in range(d)]]
        B_can_acb = build_op_acb(A_p, B_p)
        B_opp_acb = build_op_acb(A_opp, B_p)

        cd_arb = [arb(0)] + [arb(2) / (arb(d - 1) * (pi_a * arb(r) / arb(2 * d)).cos()) for r in range(1, d)]
        for jp in range(d):
            for kp in range(d):
                for j in range(d):
                    for k in range(d):
                        dj = jp - j
                        dk = kp - k
                        if dj == dk and dj != 0:
                            exp_can = acb(cd_arb[abs(dj)], 0)
                        else:
                            exp_can = acb(0)
                        assert abs(B_can_acb[jp * d + kp][j * d + k] - exp_can) < tol

                        if dj == dk and dj != 0:
                            r = abs(dj)
                            exp_opp = acb(cd_arb[r] * (arb(2) * pi_a * arb(r) / arb(d)).cos(), 0)
                        elif (dj - dk) == d and dj > 0:
                            r = dj
                            exp_opp = acb(0, -cd_arb[d - r] * (arb(2) * pi_a * arb(r) / arb(d)).sin())
                        elif (dk - dj) == d and dj < 0:
                            r = -dj
                            exp_opp = acb(0, cd_arb[d - r] * (arb(2) * pi_a * arb(r) / arb(d)).sin())
                        else:
                            exp_opp = acb(0)
                        assert abs(B_opp_acb[jp * d + kp][j * d + k] - exp_opp) < tol
        # Direct operational classical-outcome-relabeling verification at d=4
        if d == 4:
            W4 = W_SMALL_D[4]
            psi4 = [acb(0)] * (4 ** 3)
            n4 = 0
            for b_i in range(4):
                for c_i in range(4):
                    a_i = (b_i + c_i) % 4
                    w_v = W4[b_i][c_i]
                    n4 += w_v * w_v
                    psi4[a_i * 16 + b_i * 4 + c_i] = acb(w_v, 0) if (b_i + c_i <= 3) else acb(0, w_v)
            rho_ac = [[acb(0)] * 16 for _ in range(16)]
            for a1 in range(4):
                for c1_i in range(4):
                    for a2 in range(4):
                        for c2_i in range(4):
                            rho_ac[a1 * 4 + c1_i][a2 * 4 + c2_i] = sum(
                                psi4[a1 * 16 + b_i * 4 + c1_i] * psi4[a2 * 16 + b_i * 4 + c2_i].conjugate()
                                for b_i in range(4)
                            ) / arb(n4)
            probs = [[[[acb(0)] * 4 for _ in range(4)] for _ in range(2)] for _ in range(2)]
            for x_i in range(2):
                for y_i in range(2):
                    for a_out in range(4):
                        for c_out in range(4):
                            Pa = A_p[x_i][a_out]
                            Pc = B_p[y_i][c_out]
                            val_p = acb(0)
                            for a1 in range(4):
                                for a2 in range(4):
                                    pa_e = Pa[a2][a1]
                                    for c1_i in range(4):
                                        for c2_i in range(4):
                                            val_p += rho_ac[a1 * 4 + c1_i][a2 * 4 + c2_i] * pa_e * Pc[c2_i][c1_i]
                            probs[x_i][y_i][a_out][c_out] = val_p
            def classical_cglmp_from_raw(s1_cl, s2_cl):
                tot = arb(0)
                for k_i in range(2):
                    w_k = arb_frac(Fraction(1) - Fraction(2 * k_i, 3))
                    for a_raw in range(4):
                        for c_raw in range(4):
                            a1p = (a_raw + s1_cl) % 4
                            a2p = (a_raw + s2_cl) % 4
                            p00 = probs[0][0][a_raw][c_raw].real
                            p10 = probs[1][0][a_raw][c_raw].real
                            p11 = probs[1][1][a_raw][c_raw].real
                            p01 = probs[0][1][a_raw][c_raw].real
                            if (a1p - c_raw) % 4 == k_i:
                                tot += w_k * p00
                            if (c_raw - a2p) % 4 == (k_i + 1) % 4:
                                tot += w_k * p10
                            if (a2p - c_raw) % 4 == k_i:
                                tot += w_k * p11
                            if (c_raw - a1p) % 4 == k_i:
                                tot += w_k * p01
                            if (a1p - c_raw) % 4 == (-k_i - 1) % 4:
                                tot -= w_k * p00
                            if (c_raw - a2p) % 4 == (-k_i) % 4:
                                tot -= w_k * p10
                            if (a2p - c_raw) % 4 == (-k_i - 1) % 4:
                                tot -= w_k * p11
                            if (c_raw - a1p) % 4 == (-k_i - 1) % 4:
                                tot -= w_k * p01
                return tot
            val_pos = classical_cglmp_from_raw(1, -1)
            val_op = sum(rho_ac[i][j] * B_opp_acb[j][i] for i in range(16) for j in range(16)).real
            assert abs(val_pos - val_op) < tol
            assert val_pos > arb(207) / arb(100)
            val_neg = classical_cglmp_from_raw(-1, 1)
            assert val_neg < arb(-128) / arb(100)
    print("[Stage 3] Raw-projector Arb enclosure checks (d=2..6, <1e-60), direct classical-relabeling check (d=4), & exact LHV=2 (d=2..4) PASSED")


def build_faulhaber_polynomials():
    """Stage 4: Exact SymPy Faulhaber 1D reduction for BERNSTEIN_DEG5_COEFFS."""
    deg = 5
    x, y, t, u = sp.symbols("x y t u", rational=True)
    P = sp.Integer(0)
    for (i, j, k), c in BERNSTEIN_DEG5_COEFFS.items():
        if c == 0:
            continue
        cm = factorial(deg) // (factorial(i) * factorial(j) * factorial(k))
        P += sp.Integer(c * cm) * x ** i * y ** j * (1 - x - y) ** k
    P = sp.expand(P)

    n_sym = sp.Symbol("n")
    k_sym = sp.Symbol("k")
    faul = {p: sp.expand(sp.summation(k_sym ** p, (k_sym, 0, n_sym))) for p in range(2 * deg + 3)}

    def sum_tri(expr_bc, b_sym, c_sym, M_expr):
        poly_b = sp.Poly(sp.expand(expr_bc), b_sym)
        inner = sum(coeff * faul[p].subs(n_sym, M_expr - c_sym) for (p,), coeff in poly_b.terms())
        poly_c = sp.Poly(sp.expand(inner), c_sym)
        return sp.expand(sum(coeff * faul[q].subs(n_sym, M_expr) for (q,), coeff in poly_c.terms()))

    b, c, r, d, bp = sp.symbols("b c r d bp")
    xb = (b + sp.Rational(1, 2)) / d
    yc = (c + sp.Rational(1, 2)) / d
    P_bc = sp.expand(P.subs({x: xb, y: yc}) * d ** deg)
    P_brc = sp.expand(P.subs({x: (b + r + sp.Rational(1, 2)) / d, y: yc}) * d ** deg)
    P_bcr = sp.expand(P.subs({x: xb, y: (c + r + sp.Rational(1, 2)) / d}) * d ** deg)
    P2_bcr = sp.expand(P.subs({x: 1 - xb, y: 1 - (c + r + sp.Rational(1, 2)) / d}) * d ** deg)

    P2 = sp.expand(P_bc ** 2)
    norm_poly = sp.expand((sum_tri(P2, b, c, d - 1) + sum_tri(P2, b, c, d - 2)).subs(d, 1 / u) * u ** (2 * deg + 2))
    G_AB = sp.expand(
        (sum_tri(sp.expand(P_bc * P_brc), b, c, d - 1 - r) + sum_tri(sp.expand(P_bc * P_brc), b, c, d - 2 - r)).subs(
            {r: t / u, d: 1 / u}
        )
        * u ** (2 * deg + 2)
    )
    G_cos = sp.expand(
        (sum_tri(sp.expand(P_bc * P_bcr), b, c, d - 1 - r) + sum_tri(sp.expand(P_bc * P_bcr), b, c, d - 2 - r)).subs(
            {r: t / u, d: 1 / u}
        )
        * u ** (2 * deg + 2)
    )
    expr_sin = sp.expand(sp.expand(P_bc * P2_bcr).subs(b, d - r - c + bp))
    inner_sin = sum(coeff * faul[p].subs(n_sym, r - 1) for (p,), coeff in sp.Poly(expr_sin, bp).terms())
    gsin = sum(coeff * faul[q].subs(n_sym, d - 1 - r) for (q,), coeff in sp.Poly(sp.expand(inner_sin), c).terms())
    G_sin = sp.expand(gsin.subs({r: t / u, d: 1 / u}) * u ** (2 * deg + 2))

    p_N = sp.Poly(norm_poly, u)
    p_AB = sp.Poly(G_AB, u)
    p_cos = sp.Poly(G_cos, u)
    p_sin = sp.Poly(G_sin, u)
    for poly_u in (p_N, p_AB, p_cos, p_sin):
        for (pw,), _ in poly_u.terms():
            assert pw % 2 == 0, f"Unexpected odd power u^{pw}!"

    assert sp.simplify(G_AB.subs(t, 1)) == 0
    assert sp.simplify(G_cos.subs(t, 1)) == 0
    assert sp.simplify(G_sin.subs(t, 1)) == 0
    assert sp.simplify(G_sin.subs(t, 0)) == 0

    I0 = p_N.nth(0)
    assert I0 == sp.Rational(4309, 1386)
    assert sp.simplify(p_AB.nth(0).subs(t, 0) - I0) == 0
    assert sp.simplify(p_cos.nth(0).subs(t, 0) - I0) == 0
    assert sp.simplify(sp.cancel(p_AB.nth(0) / (1 - t)).subs(t, 1)) == 0
    assert sp.simplify(sp.cancel(p_cos.nth(0) / (1 - t)).subs(t, 1)) == 0
    assert sp.simplify(sp.cancel(p_sin.nth(0) / (1 - t)).subs(t, 1) - sp.Rational(1853, 231)) == 0

    # Exact rational (Q) 2D-vs-1D identity check at d=12 (zero tolerance!)
    d_chk = 12
    X1_q = [[Fraction(0)] * d_chk for _ in range(d_chk)]
    X2_q = [[Fraction(0)] * d_chk for _ in range(d_chk)]
    P_terms = [(px, py, Fraction(int(sp.fraction(cf)[0]), int(sp.fraction(cf)[1]))) for (px, py), cf in sp.Poly(P, x, y).terms()]
    for bi in range(d_chk):
        xb_q = Fraction(2 * bi + 1, 2 * d_chk)
        xb_1 = Fraction(1) - xb_q
        for ci in range(d_chk):
            yc_q = Fraction(2 * ci + 1, 2 * d_chk)
            if bi + ci <= d_chk - 1:
                val = Fraction(0)
                for px, py, cf in P_terms:
                    val += cf * (xb_q ** px) * (yc_q ** py)
                X1_q[bi][ci] = val
            else:
                yc_1 = Fraction(1) - yc_q
                val = Fraction(0)
                for px, py, cf in P_terms:
                    val += cf * (xb_1 ** px) * (yc_1 ** py)
                X2_q[bi][ci] = val

    def sp_to_frac(expr):
        num, den = sp.fraction(sp.together(expr))
        return Fraction(int(num), int(den))

    n2_2d_q = sum(X1_q[bi][ci] ** 2 + X2_q[bi][ci] ** 2 for bi in range(d_chk) for ci in range(d_chk)) / Fraction(d_chk * d_chk)
    assert n2_2d_q == sp_to_frac(norm_poly.subs(u, sp.Rational(1, d_chk)))

    for rr in range(1, d_chk):
        s_ab = Fraction(0)
        s_cos = Fraction(0)
        s_sin = Fraction(0)
        for bi in range(d_chk):
            for ci in range(d_chk):
                if bi + ci <= d_chk - 1:
                    if bi + rr <= d_chk - 1 - ci:
                        s_ab += X1_q[bi][ci] * X1_q[bi + rr][ci]
                    if ci + rr <= d_chk - 1 - bi:
                        s_cos += X1_q[bi][ci] * X1_q[bi][ci + rr]
                    elif ci + rr < d_chk:
                        s_sin += X1_q[bi][ci] * X2_q[bi][ci + rr]
                else:
                    if bi + rr < d_chk:
                        s_ab += X2_q[bi][ci] * X2_q[bi + rr][ci]
                    if ci + rr < d_chk:
                        s_cos += X2_q[bi][ci] * X2_q[bi][ci + rr]
        t_val = sp.Rational(rr, d_chk)
        u_val = sp.Rational(1, d_chk)
        assert s_ab / Fraction(d_chk * d_chk) == sp_to_frac(G_AB.subs({t: t_val, u: u_val}))
        assert s_cos / Fraction(d_chk * d_chk) == sp_to_frac(G_cos.subs({t: t_val, u: u_val}))
        assert s_sin / Fraction(d_chk * d_chk) == sp_to_frac(G_sin.subs({t: t_val, u: u_val}))
    print("[Stage 4] Exact Faulhaber 1D reduction, evenness, (1-t) divisibility & exact-Q d=12 2D-vs-1D identity PASSED")
    return t, u, p_N, p_AB, p_cos, p_sin


def arb_poly_eval(poly_t, x_arb):
    """Evaluate a SymPy Poly in t at an Arb ball x_arb via Horner's method."""
    coeffs = poly_t.all_coeffs()
    res = arb(0)
    for cf in coeffs:
        res = res * x_arb + arb_frac(cf)
    return res


def sinc_halfpi_jet(s_arb):
    """Return rigorous Arb enclosures (g, g', g'') for g(s) = sin((pi/2)*s)/s on |s| <= 3/5."""
    s_bound = arb(3) / arb(5)
    assert abs(s_arb).upper() <= s_bound
    half_pi = arb.pi() / arb(2)
    N = 18
    assert (half_pi * s_bound) ** 2 / arb((2 * N + 2) * (2 * N + 3)) < arb(1) / arb(2)
    s2 = s_arb * s_arb
    g0 = arb(0)
    g1 = arb(0)
    g2 = arb(0)
    hp_pow = half_pi
    s_pow_0 = arb(1)
    for k in range(N):
        sgn = arb(1) if k % 2 == 0 else arb(-1)
        term_c = sgn * hp_pow / arb(factorial(2 * k + 1))
        g0 += term_c * s_pow_0
        if k >= 1:
            g1 += term_c * arb(2 * k) * (s_arb ** (2 * k - 1))
            g2 += term_c * arb(2 * k * (2 * k - 1)) * (s_arb ** (2 * k - 2))
        hp_pow *= half_pi * half_pi
        s_pow_0 *= s2
    hp_tail = (half_pi ** (2 * N + 1)) / arb(factorial(2 * N + 1))
    r0 = hp_tail * (s_bound ** (2 * N)) * arb(2)
    r1 = hp_tail * arb(2 * N) * (s_bound ** (2 * N - 1)) * arb(2)
    r2 = hp_tail * arb(2 * N * (2 * N - 1)) * (s_bound ** (2 * N - 2)) * arb(2)
    return g0 + arb(0, r0), g1 + arb(0, r1), g2 + arb(0, r2)


def inv_sinc_halfpi_jet(t_arb, near_one):
    """Return rigorous Arb enclosures (phi, phi', phi'') wrt t for phi(t) = (1 - t) / cos((pi/2)*t)."""
    half_pi = arb.pi() / arb(2)
    if near_one:
        s = arb(1) - t_arb
        g, gp, gpp = sinc_halfpi_jet(s)
        phi = arb(1) / g
        phip = gp / (g * g)
        phipp = (arb(2) * gp * gp - g * gpp) / (g * g * g)
        return phi, phip, phipp
    else:
        u = arb(1) - t_arb
        c = (half_pi * t_arb).cos()
        sn = (half_pi * t_arb).sin()
        sec = arb(1) / c
        secp = half_pi * sn / (c * c)
        secpp = (half_pi * half_pi) * (arb(1) + sn * sn) / (c * c * c)
        phi = u * sec
        phip = -sec + u * secp
        phipp = arb(-2) * secp + u * secpp
        return phi, phip, phipp


def stage5_and_6_certify_all_d(t, u, p_N, p_AB, p_cos, p_sin):
    """Stage 5: Rigorous Arb continuum integrals + C^2 bounds -> certified d_0.
    Stage 6: Direct Arb certification of ALL finite 4 <= d < d_0.
    """
    two_pi = arb(2) * arb.pi()
    I0 = arb_frac(p_N.nth(0))

    Q_AB = {}
    Q_cos = {}
    Q_sin = {}
    for j in (0, 2, 4, 6, 8, 10):
        Q_AB[j] = sp.Poly(sp.cancel(p_AB.nth(j) / (1 - t)), t)
        Q_cos[j] = sp.Poly(sp.cancel(p_cos.nth(j) / (1 - t)), t)
        Q_sin[j] = sp.Poly(sp.cancel(p_sin.nth(j) / (1 - t)), t)

    Q_AB_0_d1 = sp.Poly(sp.diff(Q_AB[0].as_expr(), t), t)
    Q_AB_0_d2 = sp.Poly(sp.diff(Q_AB[0].as_expr(), t, 2), t)
    Q_cos_0_d1 = sp.Poly(sp.diff(Q_cos[0].as_expr(), t), t)
    Q_cos_0_d2 = sp.Poly(sp.diff(Q_cos[0].as_expr(), t, 2), t)
    Q_sin_0_d1 = sp.Poly(sp.diff(Q_sin[0].as_expr(), t), t)
    Q_sin_0_d2 = sp.Poly(sp.diff(Q_sin[0].as_expr(), t, 2), t)

    def eval_h0_jet(t_ball, near_one):
        phi, phip, phipp = inv_sinc_halfpi_jet(t_ball, near_one)
        q = arb_poly_eval(Q_AB[0], t_ball)
        qp = arb_poly_eval(Q_AB_0_d1, t_ball)
        qpp = arb_poly_eval(Q_AB_0_d2, t_ball)
        hAB = arb(4) * q * phi
        hAB_pp = arb(4) * (qpp * phi + arb(2) * qp * phip + q * phipp)

        cs = (two_pi * t_ball).cos()
        sn = (two_pi * t_ball).sin()
        qc = arb_poly_eval(Q_cos[0], t_ball)
        qcp = arb_poly_eval(Q_cos_0_d1, t_ball)
        qcpp = arb_poly_eval(Q_cos_0_d2, t_ball)
        qs = arb_poly_eval(Q_sin[0], t_ball)
        qsp = arb_poly_eval(Q_sin_0_d1, t_ball)
        qspp = arb_poly_eval(Q_sin_0_d2, t_ball)
        F = cs * qc - sn * qs
        Fp = cs * (qcp - two_pi * qs) - sn * (qsp + two_pi * qc)
        Fpp = (
            cs * (qcpp - arb(2) * two_pi * qsp - (two_pi * two_pi) * qc)
            - sn * (qspp + arb(2) * two_pi * qcp - (two_pi * two_pi) * qs)
        )
        hAC = arb(4) * F * phi
        hAC_pp = arb(4) * (Fpp * phi + arb(2) * Fp * phip + F * phipp)
        return hAB, hAB_pp, hAC, hAC_pp

    K = 1600
    assert K % 2 == 0
    M2_AB = arb(0)
    M2_AC = arb(0)
    int_AB_sum = arb(0)
    int_AC_sum = arb(0)
    B_AB = {j: arb(0) for j in (2, 4, 6, 8, 10)}
    B_AC = {j: arb(0) for j in (2, 4, 6, 8, 10)}

    for idx in range(K):
        near_one = idx >= K // 2
        mid = arb(2 * idx + 1) / arb(2 * K)
        rad = arb(1) / arb(2 * K)
        t_box = arb(mid, rad)

        _, ab_pp_box, _, ac_pp_box = eval_h0_jet(t_box, near_one)
        ab_pp_ub = abs(ab_pp_box).upper()
        ac_pp_ub = abs(ac_pp_box).upper()
        if ab_pp_ub > M2_AB:
            M2_AB = ab_pp_ub
        if ac_pp_ub > M2_AC:
            M2_AC = ac_pp_ub

        ab_mid, _, ac_mid, _ = eval_h0_jet(mid, near_one)
        int_AB_sum += ab_mid
        int_AC_sum += ac_mid

        phi_box, _, _ = inv_sinc_halfpi_jet(t_box, near_one)
        cs_box = (two_pi * t_box).cos()
        sn_box = (two_pi * t_box).sin()
        for j in (2, 4, 6, 8, 10):
            hab_j = arb(4) * arb_poly_eval(Q_AB[j], t_box) * phi_box
            hac_j = arb(4) * (cs_box * arb_poly_eval(Q_cos[j], t_box) - sn_box * arb_poly_eval(Q_sin[j], t_box)) * phi_box
            u1 = abs(hab_j).upper()
            u2 = abs(hac_j).upper()
            if u1 > B_AB[j]:
                B_AB[j] = u1
            if u2 > B_AC[j]:
                B_AC[j] = u2

    I_AB = int_AB_sum / arb(K) + arb(0, M2_AB / arb(24 * K * K))
    I_AC = int_AC_sum / arb(K) + arb(0, M2_AC / arb(24 * K * K))

    gap_AB = (I_AB - arb(2) * I0).lower()
    gap_AC = (I_AC - arb(2) * I0).lower()
    assert gap_AB > arb(0) and gap_AC > arb(0)

    d0 = None
    C_AB_final = None
    C_AC_final = None
    C_N_final = None
    for d_cand in range(20, 500):
        C_N = arb(0)
        C_AB = M2_AB / arb(12)
        C_AC = M2_AC / arb(12)
        for j in (2, 4, 6, 8, 10):
            scale_d = arb(d_cand) ** (j - 2)
            C_N += abs(arb_frac(p_N.nth(j))) / scale_d
            C_AB += B_AB[j] / scale_d
            C_AC += B_AC[j] / scale_d
        lhs_AB = arb(d_cand * d_cand) * gap_AB
        rhs_AB = (C_AB + arb(2) * C_N).upper()
        lhs_AC = arb(d_cand * d_cand) * gap_AC
        rhs_AC = (C_AC + arb(2) * C_N).upper()
        if lhs_AB > rhs_AB and lhs_AC > rhs_AC:
            d0 = d_cand
            C_AB_final = C_AB.upper()
            C_AC_final = C_AC.upper()
            C_N_final = C_N.upper()
            break
    assert d0 is not None, "Failed to find certified d0 < 500!"
    print(
        f"[Stage 5] Rigorous Arb continuum certification PASSED:\n"
        f"    I0 = 4309/1386 = {I0.str(18)}\n"
        f"    I_AB/I0 = {(I_AB / I0).str(18)},  I_AC/I0 = {(I_AC / I0).str(18)}\n"
        f"    M2_AB <= {M2_AB.str(10)}, M2_AC <= {M2_AC.str(10)}\n"
        f"    C_AB <= {C_AB_final.str(10)}, C_AC <= {C_AC_final.str(10)}, C_N <= {C_N_final.str(10)}\n"
        f"    CERTIFIED THRESHOLD: d_0 = {d0} (holds rigorously for ALL integers d >= {d0}!)"
    )

    pi_a = arb.pi()
    small_d_cert = {}
    for d in range(4, 12):
        W = W_SMALL_D[d]
        cd = [arb(0)] + [arb(2) / (arb(d - 1) * (pi_a * arb(rr) / arb(2 * d)).cos()) for rr in range(1, d)]
        kcos = [arb(0)] + [cd[rr] * (arb(2) * pi_a * arb(rr) / arb(d)).cos() for rr in range(1, d)]
        ksin = [arb(0)] + [cd[rr] * (arb(2) * pi_a * arb(rr) / arb(d)).sin() for rr in range(1, d)]
        n2 = sum(W[b][c] * W[b][c] for b in range(d) for c in range(d))
        num_ab = arb(0)
        num_ac = arb(0)
        for b in range(d):
            for c in range(d):
                w1 = arb(W[b][c])
                in_n1 = b + c <= d - 1
                if in_n1:
                    for bp in range(d - c):
                        if bp != b:
                            num_ab += w1 * arb(W[bp][c]) * cd[abs(bp - b)]
                    for cp in range(d):
                        if cp == c:
                            continue
                        r = abs(cp - c)
                        if b + cp <= d - 1:
                            num_ac += w1 * arb(W[b][cp]) * kcos[r]
                        else:
                            num_ac -= w1 * arb(W[b][cp]) * ksin[r]
                else:
                    for bp in range(d - c, d):
                        if bp != b:
                            num_ab += w1 * arb(W[bp][c]) * cd[abs(bp - b)]
                    for cp in range(d):
                        if cp == c:
                            continue
                        r = abs(cp - c)
                        if b + cp >= d:
                            num_ac += w1 * arb(W[b][cp]) * kcos[r]
                        else:
                            num_ac -= w1 * arb(W[b][cp]) * ksin[r]
        eab = num_ab / arb(n2)
        eac = num_ac / arb(n2)
        assert eab > arb(2) and eac > arb(2), f"Failed at d={d}: AB={eab}, AC={eac}"
        small_d_cert[d] = {"norm2": n2, "ab": eab.str(52), "ac": eac.str(52)}

    med_d_cert = {}
    med_d_all = {}
    Q_AB_raw = {j: sp.Poly(p_AB.nth(j), t) for j in (0, 2, 4, 6, 8, 10)}
    Q_cos_raw = {j: sp.Poly(p_cos.nth(j), t) for j in (0, 2, 4, 6, 8, 10)}
    Q_sin_raw = {j: sp.Poly(p_sin.nth(j), t) for j in (0, 2, 4, 6, 8, 10)}
    for d in range(12, d0):
        u_a = arb(1) / arb(d)
        n2_a = sum(arb_frac(p_N.nth(j)) * (u_a ** j) for j in (0, 2, 4, 6, 8, 10))
        num_ab = arb(0)
        num_ac = arb(0)
        for rr in range(1, d):
            t_a = arb(rr) / arb(d)
            c_r = arb(2) / (arb(d - 1) * (pi_a * t_a / arb(2)).cos())
            gab = sum(arb_poly_eval(Q_AB_raw[j], t_a) * (u_a ** j) for j in (0, 2, 4, 6, 8, 10))
            gcos = sum(arb_poly_eval(Q_cos_raw[j], t_a) * (u_a ** j) for j in (0, 2, 4, 6, 8, 10))
            gsin = sum(arb_poly_eval(Q_sin_raw[j], t_a) * (u_a ** j) for j in (0, 2, 4, 6, 8, 10))
            num_ab += arb(2) * c_r * gab
            num_ac += arb(2) * c_r * ((two_pi * t_a).cos() * gcos - (two_pi * t_a).sin() * gsin)
        eab = num_ab / n2_a
        eac = num_ac / n2_a
        assert eab > arb(2) and eac > arb(2), f"Failed at d={d}: AB={eab}, AC={eac}"
        med_d_all[d] = {"ab": eab.str(22), "ac": eac.str(22)}
        if d in (12, 16, 20, 30, 40, 50, 60, d0 - 1):
            med_d_cert[d] = {"ab": eab.str(52), "ac": eac.str(52)}

    print(f"[Stage 6] Direct FLINT-Arb certification PASSED for ALL finite 4 <= d <= {d0 - 1}!")
    return {
        "d0": d0,
        "I0_str": I0.str(25),
        "I_AB_over_I0": (I_AB / I0).str(25),
        "I_AC_over_I0": (I_AC / I0).str(25),
        "M2_AB_ub": M2_AB.str(12),
        "M2_AC_ub": M2_AC.str(12),
        "C_AB_ub": C_AB_final.str(12),
        "C_AC_ub": C_AC_final.str(12),
        "C_N_ub": C_N_final.str(12),
        "small_d": small_d_cert,
        "med_d_samples": med_d_cert,
        "med_d_all": med_d_all,
    }


def main():
    stage0_ast_audit()
    r1 = stage1_d3_householder()
    r2 = stage2_d3_kgm12()
    stage3_raw_projector_and_lhv_checks()
    t, u, p_N, p_AB, p_cos, p_sin = build_faulhaber_polynomials()
    r56 = stage5_and_6_certify_all_d(t, u, p_N, p_AB, p_cos, p_sin)
    out = {"theorem1a": r1, "theorem1b": r2, "theorem2": r56}
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "certified_results.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("ZERO_FLOAT_ALL_PASS")


if __name__ == "__main__":
    main()
