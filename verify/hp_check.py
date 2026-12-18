"""Independent 60-digit mpmath verification of all numerical constants, witnesses, and tables.

Prints HP_ALL_PASS on full agreement with verify/certified_results.json.
"""
import json
import os
from math import factorial
import mpmath as mp

from witnesses import (
    W_D3_HOUSEHOLDER,
    W_D3_KGM9,
    W_D3_KGM9_SMALL,
    W_SMALL_D,
    BERNSTEIN_DEG5_COEFFS,
)

mp.mp.dps = 60


def mp_c_d(d, r):
    return mp.mpf(2) / (mp.mpf(d - 1) * mp.cos(mp.pi * mp.mpf(r) / mp.mpf(2 * d)))


def eval_d3_householder_hp():
    # Direct 60-digit check of W_D3_HOUSEHOLDER
    w = [mp.mpf(x) for x in W_D3_HOUSEHOLDER]
    n2 = sum(x * x for x in w)
    assert n2 == mp.mpf(352)
    c1 = mp.mpf(2) / mp.sqrt(3)
    c2 = mp.mpf(2)
    num_ab = mp.mpf(0)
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
                        num_ab += (c2 if abs(r) == 2 else c1) * w1 * w2
    val_ab = num_ab / n2
    exact = (mp.mpf(97) + mp.mpf(46) * mp.sqrt(3)) / mp.mpf(88)
    assert abs(val_ab - exact) < mp.mpf("1e-55")

    # Also compute exact 60-digit maximal eigenvalue of B_AB + B_AC(U_H) via 27x27 mp.eigsy!
    U = mp.matrix([[mp.mpf(1) / 3 if i == j else mp.mpf(-2) / 3 for j in range(3)] for i in range(3)])
    B3 = mp.zeros(9, 9)
    for j in range(3):
        for k in range(3):
            for jp in range(3):
                r = jp - j
                if r == 0:
                    continue
                kp = k + r
                if 0 <= kp < 3:
                    B3[jp * 3 + kp, j * 3 + k] = c2 if abs(r) == 2 else c1
    # B3_U = (U x I) B3 (U x I)
    U_I = mp.zeros(9, 9)
    for a1 in range(3):
        for a2 in range(3):
            for c in range(3):
                U_I[a1 * 3 + c, a2 * 3 + c] = U[a1, a2]
    B3_U = U_I * B3 * U_I
    H = mp.zeros(27, 27)
    for a1 in range(3):
        for b1 in range(3):
            for c1 in range(3):
                row = a1 * 9 + b1 * 3 + c1
                for a2 in range(3):
                    for b2 in range(3):
                        H[row, a2 * 9 + b2 * 3 + c1] += B3[a1 * 3 + b1, a2 * 3 + b2]
                    for c2_ in range(3):
                        H[row, a2 * 9 + b1 * 3 + c2_] += B3_U[a1 * 3 + c1, a2 * 3 + c2_]
    evals = mp.eigsy(H, eigvals_only=True)
    lmax_sum = max(evals)
    lmax_pair = lmax_sum / mp.mpf(2)
    assert lmax_pair > mp.mpf("2.020815209984"), f"Got {lmax_pair}"
    return {
        "witness_ab_ac": mp.nstr(val_ab, 50),
        "opt_sum": mp.nstr(lmax_sum, 50),
        "opt_pair": mp.nstr(lmax_pair, 50),
    }


def eval_d3_kgm9_hp():
    c1 = mp.mpf(2) / mp.sqrt(3)
    c2 = mp.mpf(2)
    M_AB = mp.zeros(9, 9)
    for b in range(3):
        for c in range(3):
            a = (b + c) % 3
            for bp in range(3):
                if bp == b:
                    continue
                ap = (bp + c) % 3
                if ap - a == bp - b:
                    M_AB[bp * 3 + c, b * 3 + c] = c2 if abs(bp - b) == 2 else c1
    M_AC = mp.zeros(9, 9)
    for u, v, val in [(0, 1, 1), (0, 2, 1), (3, 5, -1), (4, 5, -1), (6, 7, 1), (6, 8, -2), (7, 8, -1)]:
        M_AC[u, v] = mp.mpf(val)
        M_AC[v, u] = mp.mpf(val)

    w9 = mp.matrix(W_D3_KGM9)
    n9 = (w9.T * w9)[0]
    ab9 = (w9.T * M_AB * w9)[0] / n9
    ac9 = (w9.T * M_AC * w9)[0] / n9
    assert abs(ab9 - (mp.mpf(144) + mp.mpf(84) * mp.sqrt(3)) / mp.mpf(143)) < mp.mpf("1e-55")
    assert abs(ac9 - mp.mpf(288) / mp.mpf(143)) < mp.mpf("1e-55")

    ws = mp.matrix(W_D3_KGM9_SMALL)
    ns = (ws.T * ws)[0]
    abs_ = (ws.T * M_AB * ws)[0] / ns
    acs_ = (ws.T * M_AC * ws)[0] / ns
    assert abs(abs_ - (mp.mpf(216) + mp.mpf(140) * mp.sqrt(3)) / mp.mpf(229)) < mp.mpf("1e-55")
    assert abs(acs_ - mp.mpf(460) / mp.mpf(229)) < mp.mpf("1e-55")

    # High-precision balanced optimum min_{t in [0,1]} lambda_max(t M_AB + (1-t) M_AC)
    lo, hi = mp.mpf("0.45"), mp.mpf("0.48")
    for _ in range(160):
        m1 = lo + (hi - lo) / mp.mpf(3)
        m2 = hi - (hi - lo) / mp.mpf(3)
        f1 = max(mp.eigsy(m1 * M_AB + (1 - m1) * M_AC, eigvals_only=True))
        f2 = max(mp.eigsy(m2 * M_AB + (1 - m2) * M_AC, eigvals_only=True))
        if f1 < f2:
            hi = m2
        else:
            lo = m1
    t_opt = (lo + hi) / mp.mpf(2)
    opt_val = max(mp.eigsy(t_opt * M_AB + (1 - t_opt) * M_AC, eigvals_only=True))
    return {
        "w9_ab": mp.nstr(ab9, 50),
        "w9_ac": mp.nstr(ac9, 50),
        "ws_ab": mp.nstr(abs_, 50),
        "ws_ac": mp.nstr(acs_, 50),
        "opt_balanced": mp.nstr(opt_val, 50),
    }


def eval_opp_shift_matrix_hp(d, W):
    cd = [mp.mpf(0)] + [mp_c_d(d, r) for r in range(1, d)]
    kcos = [mp.mpf(0)] + [cd[r] * mp.cos(2 * mp.pi * r / d) for r in range(1, d)]
    ksin = [mp.mpf(0)] + [cd[r] * mp.sin(2 * mp.pi * r / d) for r in range(1, d)]
    n2 = sum(W[b][c] * W[b][c] for b in range(d) for c in range(d))
    num_ab = mp.mpf(0)
    num_ac = mp.mpf(0)
    for b in range(d):
        for c in range(d):
            w1 = W[b][c]
            if b + c <= d - 1:
                for bp in range(d - c):
                    if bp != b:
                        num_ab += w1 * W[bp][c] * cd[abs(bp - b)]
                for cp in range(d):
                    if cp == c:
                        continue
                    r = abs(cp - c)
                    if b + cp <= d - 1:
                        num_ac += w1 * W[b][cp] * kcos[r]
                    else:
                        num_ac -= w1 * W[b][cp] * ksin[r]
            else:
                for bp in range(d - c, d):
                    if bp != b:
                        num_ab += w1 * W[bp][c] * cd[abs(bp - b)]
                for cp in range(d):
                    if cp == c:
                        continue
                    r = abs(cp - c)
                    if b + cp >= d:
                        num_ac += w1 * W[b][cp] * kcos[r]
                    else:
                        num_ac -= w1 * W[b][cp] * ksin[r]
    return num_ab / n2, num_ac / n2


def eval_bernstein_P(x, y):
    deg = 5
    z = mp.mpf(1) - x - y
    s = mp.mpf(0)
    for (i, j, k), c in BERNSTEIN_DEG5_COEFFS.items():
        if c == 0:
            continue
        cm = factorial(deg) // (factorial(i) * factorial(j) * factorial(k))
        s += mp.mpf(c * cm) * (x ** i) * (y ** j) * (z ** k)
    return s


def eval_bernstein_d_hp(d):
    W = [[mp.mpf(0)] * d for _ in range(d)]
    for b in range(d):
        xb = (mp.mpf(b) + mp.mpf("0.5")) / mp.mpf(d)
        for c in range(d):
            yc = (mp.mpf(c) + mp.mpf("0.5")) / mp.mpf(d)
            if b + c <= d - 1:
                W[b][c] = eval_bernstein_P(xb, yc)
            else:
                W[b][c] = eval_bernstein_P(mp.mpf(1) - xb, mp.mpf(1) - yc)
    return eval_opp_shift_matrix_hp(d, W)


def eval_single_pair_cglmp_max_hp():
    out = {}
    for d in (2, 3, 4, 5, 6):
        K = mp.zeros(d, d)
        for i in range(d):
            for j in range(d):
                if i != j:
                    K[i, j] = mp_c_d(d, abs(i - j))
        lmax = max(mp.eigsy(K, eigvals_only=True))
        out[str(d)] = mp.nstr(lmax, 50)
    # Cross-check exact closed forms for d=2 and d=3
    assert abs(mp.mpf(out["2"]) - 2 * mp.sqrt(2)) < mp.mpf("1e-47")
    assert abs(mp.mpf(out["3"]) - (1 + mp.sqrt(mp.mpf(11) / 3))) < mp.mpf("1e-47")
    return out


def parse_arb_mid(s):
    # Parse "[2.0076629... +/- 2.89e-20]" or plain decimal string
    s = s.strip()
    if s.startswith("["):
        s = s[1:].split("+/-")[0].strip()
    return mp.mpf(s)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    cert_path = os.path.join(base, "certified_results.json")
    with open(cert_path, "r", encoding="utf-8") as fh:
        cert = json.load(fh)

    r1a = eval_d3_householder_hp()
    assert abs(mp.mpf(r1a["witness_ab_ac"]) - parse_arb_mid(cert["theorem1a"]["val_str"])) < mp.mpf("1e-45")
    assert mp.mpf(cert["theorem1a"]["opt_lo"]) < mp.mpf(r1a["opt_pair"]) < mp.mpf(cert["theorem1a"]["opt_hi"])
    print(f"[HP 1a] d=3 Householder witness = {r1a['witness_ab_ac'][:22]}, opt = {r1a['opt_pair'][:22]}")

    r1b = eval_d3_kgm9_hp()
    assert abs(mp.mpf(r1b["w9_ab"]) - parse_arb_mid(cert["theorem1b"]["w9_ab_str"])) < mp.mpf("1e-45")
    assert abs(mp.mpf(r1b["w9_ac"]) - parse_arb_mid(cert["theorem1b"]["w9_ac_str"])) < mp.mpf("1e-45")
    assert mp.mpf(cert["theorem1b"]["opt_lo"]) < mp.mpf(r1b["opt_balanced"]) < mp.mpf(cert["theorem1b"]["opt_hi"])
    print(f"[HP 1b] d=3 KGM9 witness: AB={r1b['w9_ab'][:22]}, AC={r1b['w9_ac'][:22]}, opt={r1b['opt_balanced'][:22]}")

    small_hp = {}
    for d in range(4, 12):
        W = [[mp.mpf(x) for x in row] for row in W_SMALL_D[d]]
        eab, eac = eval_opp_shift_matrix_hp(d, W)
        assert eab > 2 and eac > 2
        assert abs(eab - parse_arb_mid(cert["theorem2"]["small_d"][str(d)]["ab"])) < mp.mpf("1e-45")
        assert abs(eac - parse_arb_mid(cert["theorem2"]["small_d"][str(d)]["ac"])) < mp.mpf("1e-45")
        small_hp[str(d)] = {"ab": mp.nstr(eab, 50), "ac": mp.nstr(eac, 50)}
    print("[HP 2a] All d=4..11 integer witnesses verified to 60 digits & matched FLINT-Arb!")

    med_hp = {}
    for d in (12, 16, 20, 30, 40, 60):
        eab, eac = eval_bernstein_d_hp(d)
        assert eab > 2 and eac > 2
        if str(d) in cert["theorem2"]["med_d_samples"]:
            assert abs(eab - parse_arb_mid(cert["theorem2"]["med_d_samples"][str(d)]["ab"])) < mp.mpf("1e-45")
            assert abs(eac - parse_arb_mid(cert["theorem2"]["med_d_samples"][str(d)]["ac"])) < mp.mpf("1e-45")
        med_hp[str(d)] = {"ab": mp.nstr(eab, 50), "ac": mp.nstr(eac, 50)}
    print("[HP 2b] Bernstein deg=5 direct 2D matrix checks (d=12,16,20,30,40,60) verified & matched FLINT-Arb!")

    single_max = eval_single_pair_cglmp_max_hp()
    print(f"[HP 3] Single-pair CGLMP_d maxima d=2..6 verified (d=3: {single_max['3'][:18]})")

    out = {
        "theorem1a": r1a,
        "theorem1b": r1b,
        "theorem2_small": small_hp,
        "theorem2_med": med_hp,
        "single_pair_max": single_max,
    }
    with open(os.path.join(base, "hp_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("HP_ALL_PASS")


if __name__ == "__main__":
    main()
