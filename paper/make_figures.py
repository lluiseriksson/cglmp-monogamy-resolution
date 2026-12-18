"""Generate publication-quality figures using mpmath / exact arithmetic (zero float64 underflow)."""
import json
import os
import sys
from math import factorial
import mpmath as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sympy as sp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "verify"))
from witnesses import BERNSTEIN_DEG5_COEFFS

mp.mp.dps = 35


def build_h0_eval():
    deg = 5
    x, y, t, u = sp.symbols("x y t u", rational=True)
    P = sp.Integer(0)
    for (i, j, k), c in BERNSTEIN_DEG5_COEFFS.items():
        if c == 0:
            continue
        cm = factorial(deg) // (factorial(i) * factorial(j) * factorial(k))
        P += sp.Integer(c * cm) * x ** i * y ** j * (1 - x - y) ** k
    P = sp.expand(P)
    n_sym, k_sym = sp.Symbol("n"), sp.Symbol("k")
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
    return t, p_N, p_AB, p_cos, p_sin


def eval_mp_poly(poly_t, tv):
    res = mp.mpf(0)
    for cf in poly_t.all_coeffs():
        res = res * tv + mp.mpf(int(cf.p)) / mp.mpf(int(cf.q))
    return res


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(base, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    with open(os.path.join(base, "..", "verify", "certified_results.json"), "r") as fh:
        cert = json.load(fh)
    with open(os.path.join(base, "..", "verify", "hp_results.json"), "r") as fh:
        hp = json.load(fh)

    t, p_N, p_AB, p_cos, p_sin = build_h0_eval()
    I0 = mp.mpf(4309) / mp.mpf(1386)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.labelsize": 10,
        "axes.titlesize": 10.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    # === FIGURE 1: d=3 monogamy-breaking landscape + continuum 1D integrands ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)

    # Left panel: (I_AB, I_AC) plane for d=3
    ax1.fill([1.90, 2.00, 2.00, 1.90], [1.90, 1.90, 2.00, 2.00], color="#e8eef5", alpha=0.8, label=r"Local region ($\leq 2$)")
    ax1.fill([2.00, 2.05, 2.05, 2.00], [2.00, 2.00, 2.05, 2.05], color="#fde8e8", alpha=0.7, label=r"Monogamy violation ($>2, >2$)")
    xs_line = [1.90, 2.05]
    ys_line = [4.0 - x for x in xs_line]
    ax1.plot(xs_line, ys_line, "--", color="#334155", lw=1.4, label=r"Shared-labeling bound ($\mathcal{I}_{AB}+\mathcal{I}_{AC}=4$)")
    ax1.scatter([2.0], [2.0], s=48, marker="x", color="#0f766e", lw=2.0, zorder=6, label=r"Max identical-setting equal-marginal ($\rho_{AB}=\rho_{AC}$, $\leq 2$)")
    ax1.axvline(2.0, color="#64748b", lw=0.9, ls=":")
    ax1.axhline(2.0, color="#64748b", lw=0.9, ls=":")

    # Plot exact witnesses
    w27_v = float(mp.mpf(hp["theorem1a"]["witness_ab_ac"]))
    h_opt = float(mp.mpf(hp["theorem1a"]["opt_pair"]))
    w9_ab = float(mp.mpf(hp["theorem1b"]["w9_ab"]))
    w9_ac = float(mp.mpf(hp["theorem1b"]["w9_ac"]))
    kgm_opt = float(mp.mpf(hp["theorem1b"]["opt_balanced"]))

    ax1.scatter([w27_v], [w27_v], s=55, marker="o", color="#b91c1c", zorder=5, label=r"Thm 2(a) $w_{27}$ ($\frac{97+46\sqrt{3}}{88}$)")
    ax1.scatter([h_opt], [h_opt], s=55, marker="D", color="#dc2626", facecolors="none", lw=1.5, zorder=5, label=r"Thm 2(a) $U_H$ opt ($2.0208$)")
    ax1.scatter([w9_ab], [w9_ac], s=60, marker="s", color="#1d4ed8", zorder=5, label=r"Thm 2(b) $w_9$ (KGM 12-angle)")
    ax1.scatter([kgm_opt], [kgm_opt], s=65, marker="*", color="#1e40af", zorder=5, label=r"Thm 2(b) KGM opt ($2.0251$)")

    ax1.set_xlim(1.94, 2.042)
    ax1.set_ylim(1.94, 2.042)
    ax1.set_xlabel(r"$\mathcal{I}_3(\rho_{AB})$")
    ax1.set_ylabel(r"$\mathcal{I}_3(\rho_{AC})$")
    ax1.set_title(r"(a) Two-qutrit CGLMP$_3$ monogamy violation ($d=3$)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.2)
    ax1.grid(True, alpha=0.25)

    # Right panel: 1D continuum integrands h_{AB,0}(t)/I0 and h_{AC,0}(t)/I0 on [0, 1]
    Q_AB0 = sp.Poly(sp.cancel(p_AB.nth(0) / (1 - t)), t)
    Q_cos0 = sp.Poly(sp.cancel(p_cos.nth(0) / (1 - t)), t)
    Q_sin0 = sp.Poly(sp.cancel(p_sin.nth(0) / (1 - t)), t)
    ts_grid = [mp.mpf(i) / mp.mpf(250) for i in range(251)]
    y_ab, y_ac = [], []
    for tv in ts_grid:
        if tv == 1:
            phi = mp.mpf(2) / mp.pi
        else:
            phi = (1 - tv) / mp.cos(mp.pi * tv / 2)
        hab = 4 * eval_mp_poly(Q_AB0, tv) * phi / I0
        hac = 4 * (mp.cos(2 * mp.pi * tv) * eval_mp_poly(Q_cos0, tv) - mp.sin(2 * mp.pi * tv) * eval_mp_poly(Q_sin0, tv)) * phi / I0
        y_ab.append(float(hab))
        y_ac.append(float(hac))
    ts_f = [float(tv) for tv in ts_grid]
    ax2.plot(ts_f, y_ab, "-", color="#b91c1c", lw=1.8, label=r"$h_{AB,0}(t)/I_0$ ($\int = 2.01602$)")
    ax2.plot(ts_f, y_ac, "-", color="#1d4ed8", lw=1.8, label=r"$h_{AC,0}(t)/I_0$ ($\int = 2.00990$)")
    ax2.axhline(0.0, color="#64748b", lw=0.8, ls=":")
    ax2.scatter([0.0, 1.0], [4.0, 0.0], color="#0f172a", s=28, zorder=5)
    ax2.annotate(r"$h_0(0)/I_0 = 4$", xy=(0.0, 4.0), xytext=(0.12, 3.85), fontsize=8.2)
    ax2.annotate(r"$h_0(1) = 0$", xy=(1.0, 0.0), xytext=(0.76, 0.55), fontsize=8.2,
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="#334155"))
    ax2.set_xlim(-0.02, 1.03)
    ax2.set_xlabel(r"Scaled shift $t = r/d \in [0, 1]$")
    ax2.set_ylabel(r"Normalized integrand $h_0(t) / I_0$")
    ax2.set_title(r"(b) Smooth 1D Faulhaber integrands ($P_{\deg 5}$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_d3_and_integrands.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig1_d3_and_integrands.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)

    # === FIGURE 2: All-d >= 3 violation curve + rigorous certified lower bound crossing 2 at d0 = 78 ===
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0), dpi=300)

    Q_AB_raw = {j: sp.Poly(p_AB.nth(j), t) for j in (0, 2, 4, 6, 8, 10)}
    Q_cos_raw = {j: sp.Poly(p_cos.nth(j), t) for j in (0, 2, 4, 6, 8, 10)}
    Q_sin_raw = {j: sp.Poly(p_sin.nth(j), t) for j in (0, 2, 4, 6, 8, 10)}

    def eval_1d_mp(d_val):
        uv = mp.mpf(1) / mp.mpf(d_val)
        n2 = sum(mp.mpf(int(p_N.nth(j).p)) / mp.mpf(int(p_N.nth(j).q)) * (uv ** j) for j in (0, 2, 4, 6, 8, 10))
        nab = mp.mpf(0)
        nac = mp.mpf(0)
        for rr in range(1, d_val):
            tv = mp.mpf(rr) / mp.mpf(d_val)
            cr = mp.mpf(2) / (mp.mpf(d_val - 1) * mp.cos(mp.pi * tv / 2))
            gab = sum(eval_mp_poly(Q_AB_raw[j], tv) * (uv ** j) for j in (0, 2, 4, 6, 8, 10))
            gcos = sum(eval_mp_poly(Q_cos_raw[j], tv) * (uv ** j) for j in (0, 2, 4, 6, 8, 10))
            gsin = sum(eval_mp_poly(Q_sin_raw[j], tv) * (uv ** j) for j in (0, 2, 4, 6, 8, 10))
            nab += 2 * cr * gab
            nac += 2 * cr * (mp.cos(2 * mp.pi * tv) * gcos - mp.sin(2 * mp.pi * tv) * gsin)
        return float(nab / n2), float(nac / n2)

    ds_small = list(range(4, 12))
    ab_small = [float(mp.mpf(hp["theorem2_small"][str(d)]["ab"])) for d in ds_small]
    ac_small = [float(mp.mpf(hp["theorem2_small"][str(d)]["ac"])) for d in ds_small]

    ds_poly = [12, 14, 16, 18, 20, 25, 30, 40, 50, 60, 70, 78, 90, 100, 120]
    ab_poly, ac_poly = [], []
    for dv in ds_poly:
        a_v, c_v = eval_1d_mp(dv)
        ab_poly.append(a_v)
        ac_poly.append(c_v)

    ax1.axhline(2.0, color="#334155", ls="--", lw=1.2, label="Classical LHV bound ($2.0$)")
    ax1.axvspan(78, 125, color="#dcfce7", alpha=0.55, label=r"Asymptotic Arb proof ($d \geq d_0 = 78$)")
    ax1.scatter([3], [w9_ab], color="#b91c1c", marker="^", s=45, zorder=6)
    ax1.scatter([3], [w9_ac], color="#1d4ed8", marker="v", s=45, zorder=6)
    ax1.plot(ds_small, ab_small, "o-", color="#b91c1c", ms=4, lw=1.2, label=r"$\mathcal{I}_d(\rho_{AB})$ ($d=4..11$ int., $d\geq 12$ $P_{\deg 5}$)")
    ax1.plot(ds_small, ac_small, "s-", color="#1d4ed8", ms=4, lw=1.2, label=r"$\mathcal{I}_d(\rho_{AC})$ ($d=4..11$ int., $d\geq 12$ $P_{\deg 5}$)")
    ax1.plot(ds_poly, ab_poly, "o-", color="#b91c1c", ms=3.5, lw=1.5)
    ax1.plot(ds_poly, ac_poly, "s-", color="#1d4ed8", ms=3.5, lw=1.5)
    ax1.axvline(78, color="#15803d", ls=":", lw=1.2)
    ax1.set_xlim(2, 124)
    ax1.set_ylim(1.995, 2.082)
    ax1.set_xlabel(r"Local Hilbert-space dimension $d$")
    ax1.set_ylabel(r"CGLMP$_d$ value $\mathcal{I}_d$")
    ax1.set_title(r"(a) Simultaneous CGLMP$_d$ violation for $d \geq 3$ ($d \geq 4$: relabeled Fourier)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)
    ax1.grid(True, alpha=0.25)

    # Right panel: rigorous analytic lower bound vs d for d = 50..200
    d0 = cert["theorem2"]["d0"]
    def parse_arb_ub(s):
        s = s.strip()
        if s.startswith("["):
            parts = s[1:-1].split("+/-")
            return mp.mpf(parts[0].strip()) + mp.mpf(parts[1].strip())
        return mp.mpf(s)

    def parse_arb_lb(s):
        s = s.strip()
        if s.startswith("["):
            parts = s[1:-1].split("+/-")
            return mp.mpf(parts[0].strip()) - mp.mpf(parts[1].strip())
        return mp.mpf(s)

    Iab_lb = parse_arb_lb(cert["theorem2"]["I_AB_over_I0"]) * I0
    Iac_lb = parse_arb_lb(cert["theorem2"]["I_AC_over_I0"]) * I0
    C_AB = parse_arb_ub(cert["theorem2"]["C_AB_ub"])
    C_AC = parse_arb_ub(cert["theorem2"]["C_AC_ub"])
    C_N = parse_arb_ub(cert["theorem2"]["C_N_ub"])

    ds_lb = list(range(50, 201, 2))
    lb_ab = [float((dv * Iab_lb - 2 * I0 - C_AB / dv) / ((dv - 1) * (I0 + C_N / (dv * dv)))) for dv in ds_lb]
    lb_ac = [float((dv * Iac_lb - 2 * I0 - C_AC / dv) / ((dv - 1) * (I0 + C_N / (dv * dv)))) for dv in ds_lb]
    ax2.axhline(2.0, color="#334155", ls="--", lw=1.2, label="Classical bound ($2.0$)")
    ax2.plot(ds_lb, lb_ab, "-", color="#b91c1c", lw=1.8, label=r"Certified lower bound on $\mathcal{I}_d(\rho_{AB})$")
    ax2.plot(ds_lb, lb_ac, "-", color="#1d4ed8", lw=1.8, label=r"Certified lower bound on $\mathcal{I}_d(\rho_{AC})$")
    ax2.axvline(d0, color="#15803d", ls=":", lw=1.4, label=rf"Certified threshold $d_0 = {d0}$")
    ax2.axvspan(d0, 202, color="#dcfce7", alpha=0.55)
    ax2.set_xlim(50, 202)
    ax2.set_ylim(1.985, 2.018)
    ax2.set_xlabel(r"Dimension $d$")
    ax2.set_ylabel(r"Rigorous analytic lower bound")
    ax2.set_title(r"(b) Certified $O(1/d^2)$ analytic tail bound ($d \geq 78$)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_all_d_violation.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, "fig2_all_d_violation.png"), bbox_inches="tight", dpi=240)
    plt.close(fig)
    print("FIGURES_GENERATED_OK")


if __name__ == "__main__":
    main()
