"""Generate publication-grade 300-DPI figures for paper/main.tex.

Author: Lluis Eriksson
License: MIT
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 300,
})


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)

    ds = np.arange(2, 33)
    d_cont = np.linspace(2, 32, 300)

    # Panel A: E_N (bits) vs d
    en_master = 1.0 + 0.5 * np.log2(d_cont)
    en_lock = np.log2(1.0 + np.sqrt(ds))
    en_sym = np.log2(1.0 + (ds - 1.0) / (ds ** 2))

    ax1.plot(d_cont, en_master, color="#1f4e79", lw=2.0, ls="--",
             label=r"Master bound $1 + \frac{1}{2} I_{\max}^{\mathrm{prod}} = 1 + \frac{1}{2}\log_2 d$")
    ax1.plot(ds, en_lock, "o-", color="#b02a2a", lw=1.8, ms=3.5,
             label=r"Separable locking state $\log_2(1 + \sqrt{d})$")
    ax1.axhline(1.0, color="#1b7837", lw=2.0, ls="-",
                label=r"Product ceiling $\log_2 d_X = 1$ (Thm 1(2))")
    ax1.axhline(0.5, color="#5aae61", lw=1.6, ls=":",
                label=r"Classical ceiling $\frac{1}{2}\log_2 d_C = \frac{1}{2}$ (Thm 1(3))")
    ax1.plot(ds, en_sym, "s-", color="#762a83", lw=1.4, ms=3.0,
             label=r"Product sym/asym $\log_2(1 + \frac{d-1}{d^2})$")
    ax1.scatter([4], [np.log2(3.0)], color="#b02a2a", s=65, zorder=6, edgecolor="black", lw=0.8)
    ax1.annotate(r"Exact $\mathbb{Q}$ cert ($d=4$): $\log_2 3$",
                 xy=(4, np.log2(3.0)), xytext=(8.5, 1.42),
                 arrowprops=dict(arrowstyle="->", lw=0.9, color="black"),
                 fontsize=8.5)
    ax1.set_xlabel(r"Local dimension $d$")
    ax1.set_ylabel(r"Logarithmic negativity $E_N(\rho_{XA:B})$ (bits)")
    ax1.set_title(r"(a) Product No-Locking vs. Separable Locking ($d_X = 2$)")
    ax1.set_xlim(1.5, 32.5)
    ax1.set_ylim(0.0, 3.85)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Panel B: Asymptotic tightness of the 1/2 I_max^prod exponent
    ds_wide = np.array([2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], dtype=float)
    ratio_lock = np.log2(1.0 + np.sqrt(ds_wide)) / np.log2(ds_wide)
    ratio_master = (1.0 + 0.5 * np.log2(ds_wide)) / np.log2(ds_wide)

    ax2.semilogx(ds_wide, ratio_master, "D--", color="#1f4e79", lw=1.8, ms=4.5,
                 label=r"Master upper rate $\frac{1 + \frac{1}{2}\log_2 d}{\log_2 d}$")
    ax2.semilogx(ds_wide, ratio_lock, "o-", color="#b02a2a", lw=1.8, ms=4.5,
                 label=r"Locking rate $\frac{\log_2(1 + \sqrt{d})}{\log_2 d}$")
    ax2.axhline(0.5, color="#333333", lw=1.4, ls=":",
                label=r"Sharp asymptotic slope $\frac{1}{2}$")
    ax2.set_xlabel(r"Local dimension $d$ (log scale)")
    ax2.set_ylabel(r"Normalized rate $E_N(\rho_{XA:B}) / I_{\max}^{\mathrm{prod}}(A:B)$")
    ax2.set_title(r"(b) Tightness of the $\frac{1}{2}$ Coefficient on $I_{\max}^{\mathrm{prod}}$")
    ax2.set_ylim(0.42, 1.58)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.savefig(OUT / "fig1_locking_vs_nolocking.pdf")
    fig.savefig(OUT / "fig1_locking_vs_nolocking.png")
    plt.close(fig)


def make_fig2():
    fig, ax = plt.subplots(figsize=(7.6, 4.2), constrained_layout=True)
    ps = np.linspace(1.0, 6.0, 400)
    ax.axvspan(1.0, 2.0, color="#e6f4ea", alpha=0.85, label=r"Proved universal regime $p \in [1, 2]$ (Thm 2)")
    ax.axvline(2.0, color="#1b7837", lw=1.8, ls="--")
    ax.axhline(1.0, color="#333333", lw=1.3, ls="-")

    colors = ["#4575b4", "#74add1", "#f46d43", "#d73027", "#7f0000"]
    for d, col in zip([2, 4, 8, 16, 64], colors):
        num = (2.0 * d * d - 2.0) + np.power(d - 1.0, ps) + np.power(d + 1.0, ps)
        den = (2.0 * d * d) * np.power(2.0, ps)
        ratio = np.power(num / den, 1.0 / ps)
        ax.plot(ps, ratio, color=col, lw=1.8, label=rf"$d = {d}$")

    # Mark exact rational violation certificates (d=8,p=3), (d=4,p=4), (d=2,p=6)
    certs = [(3.0, 8, (1198.0 / 1024.0) ** (1.0 / 3.0), r"$(d=8,p=3)$"),
             (4.0, 4, (736.0 / 512.0) ** (1.0 / 4.0), r"$(d=4,p=4)$"),
             (6.0, 2, (736.0 / 512.0) ** (1.0 / 6.0), r"$(d=2,p=6)$")]
    for p_c, d_c, val_c, lbl in certs:
        ax.scatter([p_c], [val_c], color="black", s=45, zorder=6)
        dx = 0.14 if p_c < 5.5 else -0.95
        dy = -0.14 if p_c == 3.0 else (0.12 if p_c == 4.0 else 0.14)
        ax.annotate(lbl, xy=(p_c, val_c), xytext=(p_c + dx, val_c + dy),
                    arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8.5)

    ax.set_xlabel(r"Schatten exponent $p$")
    ax.set_ylabel(r"Normalized ratio $\|\rho_{CAB}^{(d)\,T_B}\|_p \,/\, (2^{1/p}\|\rho_A\|_p\|\rho_B\|_p)$")
    ax.set_title(r"Sharp Schatten-$p$ Phase Transition at $p = 2$ (Symmetric/Antisymmetric Family)")
    ax.set_xlim(1.0, 6.05)
    ax.set_ylim(0.55, 2.85)
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    fig.savefig(OUT / "fig2_schatten_p_phase.pdf")
    fig.savefig(OUT / "fig2_schatten_p_phase.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    print("FIGURES_GENERATED_OK")
