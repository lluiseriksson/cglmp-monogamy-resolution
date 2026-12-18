"""Parse actual Table 1, Table 2, Table 4 (Bernstein), and inline constants from paper/main.tex
and assert exact digit-for-digit parity with certified_results.json, hp_results.json, and witnesses.py.
Also enforces branding (Lluis Eriksson, zero accent) and zero-dash prose rules.
"""
import json
import os
import re
import mpmath as mp

from witnesses import (
    W_D3_HOUSEHOLDER,
    W_D3_KGM9,
    W_D3_KGM9_SMALL,
    W_SMALL_D,
    BERNSTEIN_DEG5_COEFFS,
)

mp.mp.dps = 50


def parse_arb_mid(s):
    s = s.strip()
    if s.startswith("["):
        return mp.mpf(s[1:].split("+/-")[0].strip())
    return mp.mpf(s)


def round_str(val_mp, decimals=8):
    return mp.nstr(val_mp, decimals + 5)  # we compare formatted fixed-decimal string


def fmt_fixed(val_mp, decimals=8):
    # Exact half-to-even / nearest fixed decimal formatting via mpmath
    scale = mp.mpf(10) ** decimals
    n = int(mp.nint(val_mp * scale))
    int_part, frac_part = divmod(n, 10 ** decimals)
    return f"{int_part}.{frac_part:0{decimals}d}"


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(base)
    tex_path = os.path.join(repo, "paper", "main.tex")
    with open(tex_path, "r", encoding="utf-8") as fh:
        tex = fh.read()
    with open(os.path.join(base, "certified_results.json"), "r", encoding="utf-8") as fh:
        cert = json.load(fh)
    with open(os.path.join(base, "hp_results.json"), "r", encoding="utf-8") as fh:
        hp = json.load(fh)

    # 1. Structural & Branding gates
    assert tex.count(r"\documentclass") == 1, "Expected exactly one \\documentclass"
    assert "Lluis Eriksson" in tex, "Canonical author Lluis Eriksson missing"
    assert "Lluís" not in tex and r"Llu\'is" not in tex and r"Llu\'{\i}s" not in tex, "Forbidden accented author!"
    assert "\u2014" not in tex and "\u2013" not in tex, "Forbidden em-dash or en-dash Unicode!"
    # Check zero '--' in non-comment lines (excluding LaTeX commands like \texttt{--wfail} or \texttt{--fresh})
    for lineno, line in enumerate(tex.splitlines(), 1):
        code = line.split("%")[0]
        cleaned = re.sub(r"\\texttt\{[^}]*\}", "", code)
        assert "--" not in cleaned, f"Forbidden '--' on line {lineno}: {line}"
    assert "axiom-free" not in tex.lower() and "no axioms" not in tex.lower(), "Forbidden 'axiom-free' wording!"
    assert "without floating-point" not in tex.lower(), "Forbidden 'without floating-point' wording for Arb!"
    assert "A_1 - 1" not in tex and "A_2 + 1" not in tex, "Stale inverted relabeling (A_1 - 1, A_2 + 1) found!"

    # 2. Parse REAL cells from Table 1 (tab:d3)
    m1 = re.search(r"\\label\{tab:d3\}.*?\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", tex, re.S)
    assert m1, "Could not locate Table 1 (tab:d3)"
    t1_rows = [r.strip() for r in m1.group(1).split(r"\\") if "&" in r]
    assert len(t1_rows) == 5, f"Expected 5 rows in Table 1, got {len(t1_rows)}"

    expected_t1 = [
        ("352", fmt_fixed(mp.mpf(hp["theorem1a"]["witness_ab_ac"]), 8), fmt_fixed(mp.mpf(hp["theorem1a"]["witness_ab_ac"]), 8)),
        ("1", fmt_fixed(mp.mpf(hp["theorem1a"]["opt_pair"]), 8), fmt_fixed(mp.mpf(hp["theorem1a"]["opt_pair"]), 8)),
        ("429", fmt_fixed(mp.mpf(hp["theorem1b"]["w9_ab"]), 8), fmt_fixed(mp.mpf(hp["theorem1b"]["w9_ac"]), 8)),
        ("229", fmt_fixed(mp.mpf(hp["theorem1b"]["ws_ab"]), 8), fmt_fixed(mp.mpf(hp["theorem1b"]["ws_ac"]), 8)),
        ("1", fmt_fixed(mp.mpf(hp["theorem1b"]["opt_balanced"]), 8), fmt_fixed(mp.mpf(hp["theorem1b"]["opt_balanced"]), 8)),
    ]
    for row, (exp_n, exp_ab, exp_ac) in zip(t1_rows, expected_t1):
        cells = [c.strip() for c in row.split("&")]
        assert exp_n in cells[1], f"Table 1 norm mismatch: {cells[1]} vs {exp_n}"
        assert exp_ab in cells[2], f"Table 1 AB mismatch: {cells[2]} vs {exp_ab}"
        assert exp_ac in cells[3], f"Table 1 AC mismatch: {cells[3]} vs {exp_ac}"
    print("[Parity 1] Table 1 (d=3 witnesses & optima) 5/5 rows matched digit-for-digit!")

    # 3. Parse REAL cells from Table 2 (tab:alld)
    m2 = re.search(r"\\label\{tab:alld\}.*?\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", tex, re.S)
    assert m2, "Could not locate Table 2 (tab:alld)"
    t2_rows = [r.strip() for r in m2.group(1).replace(r"\midrule", "").split(r"\\") if "&" in r]
    checked_dims = 0
    for row in t2_rows:
        cells = [c.strip() for c in row.split("&")]
        dim_cell = cells[0].replace("$", "").strip()
        if dim_cell.isdigit():
            d = int(dim_cell)
            ab_cell = cells[2].replace("$", "").strip()
            ac_cell = cells[3].replace("$", "").strip()
            if 4 <= d <= 11:
                exp_ab = fmt_fixed(mp.mpf(hp["theorem2_small"][str(d)]["ab"]), 8)
                exp_ac = fmt_fixed(mp.mpf(hp["theorem2_small"][str(d)]["ac"]), 8)
                exp_n = str(cert["theorem2"]["small_d"][str(d)]["norm2"])
                assert exp_n in cells[1], f"Table 2 norm mismatch at d={d}: {cells[1]} vs {exp_n}"
            else:
                exp_ab = fmt_fixed(parse_arb_mid(cert["theorem2"]["med_d_samples"][str(d)]["ab"]), 8)
                exp_ac = fmt_fixed(parse_arb_mid(cert["theorem2"]["med_d_samples"][str(d)]["ac"]), 8)
            assert ab_cell == exp_ab, f"Table 2 AB mismatch at d={d}: {ab_cell} vs {exp_ab}"
            assert ac_cell == exp_ac, f"Table 2 AC mismatch at d={d}: {ac_cell} vs {exp_ac}"
            checked_dims += 1
    assert checked_dims == 15, f"Expected 15 finite dimension rows in Table 2, got {checked_dims}"
    print(f"[Parity 2] Table 2 ({checked_dims} finite dimensions d=4..77) matched digit-for-digit!")

    # 4. Parse REAL Bernstein coefficients from Table 4 (tab:bernstein-coeffs)
    mb = re.search(r"\\label\{tab:bernstein-coeffs\}.*?\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", tex, re.S)
    assert mb, "Could not locate Bernstein coefficient table"
    found_b = {}
    for m in re.finditer(r"\((\d+),(\d+),(\d+)\)\s*:\s*([+-]?\d+)", mb.group(1)):
        found_b[(int(m.group(1)), int(m.group(2)), int(m.group(3)))] = int(m.group(4))
    assert found_b == BERNSTEIN_DEG5_COEFFS, f"Bernstein coeffs mismatch: {found_b} vs {BERNSTEIN_DEG5_COEFFS}"
    print("[Parity 3] All 21 Bernstein deg=5 coefficients in Table matched witnesses.py verbatim!")

    # 5. Parse explicit Appendix A matrices W^{(4)} .. W^{(11)} and verify verbatim against W_SMALL_D!
    for d in range(4, 12):
        pat = rf"W\^\{{\({d}\)\}}\s*&?=\s*\\begin\{{pmatrix\}}(.*?)\\end\{{pmatrix\}}"
        mm = re.search(pat, tex, re.S)
        assert mm, f"Could not find W^({d}) in Appendix A"
        rows = [r.strip() for r in mm.group(1).strip().split(r"\\") if r.strip()]
        mat = [[int(x.strip()) for x in r.split("&")] for r in rows]
        assert mat == W_SMALL_D[d], f"Matrix W^({d}) mismatch in Appendix A!"
    print("[Parity 4] All 8 Appendix A matrices W^(4)..W^(11) matched witnesses.py verbatim!")

    # 6. Verify d0 = 78 and key inline constants appear accurately
    assert f"d_0 = {cert['theorem2']['d0']}" in tex
    assert "6348 > 6241" in tex
    assert "21168 > 20164" in tex
    assert "4309" in tex and "1386" in tex
    print("TEX_PARITY_ALL_PASS")


if __name__ == "__main__":
    main()
