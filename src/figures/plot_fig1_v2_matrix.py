"""Generate pure-vector conceptual JFM Fig. 1 (editable vector PDF + 600 DPI PNG)
with three cleanly separated, equally aligned panels (a), (b), (c):
  (a) Transfer across scales (vector eddy cascade + coincident analytic E(k)).
  (b) Modal decomposition u_hat(k) = A(k) d(k) (transverse vector ellipse & Haar phase rotation).
  (c) Crossed reconstructions (2x2 matrix: SCR, Crossed, FRZ, NL).

Usage:
  python3 plot_fig1_v2_matrix.py [--out-dir DIR] [--font-dir DIR] [--require-tnr]
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle


def configure_fonts(font_dir: Path | None, require_tnr: bool) -> str:
    if font_dir is not None and font_dir.is_dir():
        for fname in (
            "times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf",
            "Times New Roman.ttf", "Times New Roman Bold.ttf",
            "Times New Roman Italic.ttf", "Times New Roman Bold Italic.ttf",
        ):
            fpath = font_dir / fname
            if fpath.is_file():
                font_manager.fontManager.addfont(str(fpath))

    available = {f.name for f in font_manager.fontManager.ttflist}
    if "Times New Roman" in available:
        chosen = "Times New Roman"
    elif require_tnr:
        raise RuntimeError("Genuine 'Times New Roman' font not found.")
    else:
        chosen = "Liberation Serif"

    plt.rcParams.update({
        "font.family": chosen,
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "axes.labelsize": 7.4,
        "axes.titlesize": 7.8,
        "text.color": "#000000",
        "axes.labelcolor": "#000000",
        "axes.edgecolor": "#000000",
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    return chosen


def draw_vortex(ax, x, y, r, q, tilt, flip=1, col="#222222"):
    """Crisp tapered vector eddy spiral inherited from original figure1.py."""
    t = np.linspace(0.09, 3.60 * np.pi, 220)
    th = flip * t
    z = r * (1.0 - 0.88 * (t / t[-1]) ** 0.87)
    X = z * np.cos(th)
    Y = z * np.sin(th) * q
    Xr = x + X * np.cos(tilt) - Y * np.sin(tilt)
    Yr = y + X * np.sin(tilt) + Y * np.cos(tilt)
    dX, dY = np.gradient(Xr), np.gradient(Yr)
    d = np.hypot(dX, dY) + 1e-12
    w = (0.17 + 0.022 * r) * (np.sin(np.pi * t / t[-1]) ** 0.66) + 0.025
    ax.fill(
        np.r_[Xr + w * dY / d, (Xr - w * dY / d)[::-1]],
        np.r_[Yr - w * dX / d, (Yr + w * dX / d)[::-1]],
        facecolor=col, edgecolor="none", lw=0, zorder=3,
    )


def draw_mini_glyph(ax, cx, cy, norm_level: str, dir_kind: str,
                    c_green="#1B6B44", c_purp="#6B4C9A"):
    bar_w = 0.56 if norm_level == "init" else 0.90
    bar_col = "#7A828C" if norm_level == "init" else c_green
    bx0 = cx - 1.10
    ax.add_patch(Rectangle(
        (bx0, cy - 0.14), bar_w, 0.28,
        facecolor=bar_col, alpha=0.82, edgecolor="#000000", lw=0.45, zorder=4
    ))
    ax.add_patch(Rectangle(
        (bx0, cy - 0.14), 0.90, 0.28,
        facecolor="none", edgecolor="#CCCCCC", lw=0.4, ls=":", zorder=3
    ))

    ex, ey = cx + 0.62, cy
    th = np.linspace(0, 2 * np.pi, 140)
    if dir_kind == "scr":
        c2 = np.array([0.46, 0.16 + 0.24j]) * np.exp(1j * np.deg2rad(115.0))
        col = c_purp
    else:
        c2 = np.array([0.22 + 0.30j, 0.38 - 0.12j])
        col = c_green
    u = np.real(c2[:, None] * np.exp(1j * th[None, :]))
    scale = 0.42 / np.max(np.hypot(u[0], u[1]))
    u *= scale
    u0 = np.real(c2) * scale

    ax.plot(ex + u[0], ey + u[1], color=col, lw=0.95, zorder=4)
    ax.add_patch(FancyArrowPatch(
        (ex, ey), (ex + u0[0], ey + u0[1]),
        arrowstyle="-|>", mutation_scale=4.8, lw=0.95,
        color=col, shrinkA=0, shrinkB=0, zorder=5,
    ))
    ax.plot(ex, ey, marker="o", ms=1.6, color="#000000", zorder=6)


def build_figure(out_pdf: Path, out_png: Path):
    C_INK    = "#000000"
    C_CHAR   = "#222222"
    C_ORANGE = "#DA642E"  # Forward transfer (+) matching Fig3.pdf
    C_BLUE   = "#32648E"  # Local backscatter (-) matching Fig3.pdf
    C_GREEN  = "#1B6B44"  # NL evolved
    C_PURP   = "#6B4C9A"  # SCR/FRZ scrambled

    # Full JFM text width (13.50 cm) x compact height (6.35 cm, < half page)
    fig = plt.figure(figsize=(13.50 / 2.54, 6.35 / 2.54), dpi=300)

    # Three crisp, cleanly aligned panel headers on identical top baseline
    fig.text(0.014, 0.962, r"$\mathbf{(a)}$ Transfer across scales",
             fontsize=8.2, ha="left", va="top", color=C_INK)
    fig.text(0.366, 0.962, r"$\mathbf{(b)}$ Modal decomposition",
             fontsize=8.2, ha="left", va="top", color=C_INK)
    fig.text(0.630, 0.962, r"$\mathbf{(c)}$ Crossed reconstructions",
             fontsize=8.2, ha="left", va="top", color=C_INK)

    # =======================================================================
    # PANEL (a): Transfer across scales + coincident analytic spectrum E(k)
    # =======================================================================
    ax_a = fig.add_axes([0.012, 0.385, 0.326, 0.505])
    ax_a.set_xlim(0, 134)
    ax_a.set_ylim(104, 0)
    ax_a.axis("off")

    ax_a.text(67, 10, r"Net forward transfer ($+\Pi_\ell$)", fontsize=7.2,
              ha="center", va="center", color=C_INK)
    ax_a.add_patch(FancyArrowPatch(
        (10, 22), (124, 22), arrowstyle="-|>",
        connectionstyle="arc3,rad=-0.05", color=C_ORANGE,
        lw=1.35, mutation_scale=8.0, shrinkA=0, shrinkB=0,
    ))

    eddies = [
        (28, 49, 19.5, 0.68, -0.37,  1, C_CHAR),
        (59, 50, 12.2, 0.75,  0.24, -1, C_ORANGE),
        (72, 58,  8.4, 0.62, -0.31,  1, C_ORANGE),
        (73, 40,  7.0, 0.65,  0.18, -1, C_ORANGE),
        (86, 51,  5.8, 0.66, -0.40,  1, C_ORANGE),
        (95, 41,  4.5, 0.75,  0.15, -1, C_ORANGE),
        (95, 59,  4.4, 0.80, -0.29,  1, C_BLUE),
        (103, 50, 4.8, 0.61,  0.25, -1, C_ORANGE),
        (108, 39, 4.2, 0.80, -0.08,  1, C_ORANGE),
        (114, 59, 4.0, 0.82, -0.30, -1, C_ORANGE),
        (119, 47, 3.8, 0.65,  0.60,  1, C_BLUE),
        (124, 59, 3.0, 0.80,  0.25, -1, C_ORANGE),
        (123, 39, 3.6, 0.66,  0.10, -1, C_ORANGE),
    ]
    for vals in eddies:
        draw_vortex(ax_a, *vals)

    ax_a.text(28, 72, "Large", fontsize=6.9, ha="center", va="center", color=C_INK)
    ax_a.text(72, 72, "Intermediate", fontsize=6.9, ha="center", va="center", color=C_INK)
    ax_a.text(113, 72, "Small", fontsize=6.9, ha="center", va="center", color=C_INK)

    ax_a.add_patch(FancyArrowPatch(
        (124, 83), (10, 83), arrowstyle="-|>",
        connectionstyle="arc3,rad=-0.05", color=C_BLUE,
        lw=1.15, mutation_scale=7.5, shrinkA=0, shrinkB=0,
    ))
    ax_a.text(67, 95, r"Local backscatter ($-\Pi_\ell$)", fontsize=7.2,
              ha="center", va="center", color=C_INK)

    ax_sp = fig.add_axes([0.058, 0.105, 0.270, 0.235])
    ks = np.logspace(0, 1.32, 120)
    Ek = (ks**2 / (1.0 + (ks / 2.2)**2)**(11.0 / 6.0)) * np.exp(-0.08 * ks)
    ax_sp.loglog(ks, Ek, color=C_ORANGE, lw=1.45, ls="-", label=r"$\boldsymbol{v}$ ($+\Pi_\ell$)")
    ax_sp.loglog(ks, Ek, color=C_BLUE, lw=1.45, ls=(0, (3.2, 2.2)),
                 marker="o", markersize=2.1, markevery=22, markerfacecolor="white",
                 markeredgecolor=C_BLUE, markeredgewidth=0.6, label=r"$-\boldsymbol{v}$ ($-\Pi_\ell$)")
    ax_sp.set_xticks([]); ax_sp.set_yticks([])
    ax_sp.minorticks_off()
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)
    ax_sp.set_xlabel(r"Wavenumber $k$", fontsize=6.9, labelpad=2.0)
    ax_sp.set_ylabel(r"$E(k)$", fontsize=7.1, labelpad=2.0)
    ax_sp.legend(frameon=False, fontsize=6.3, loc="lower left", handlelength=1.7,
                 borderpad=0.15, labelspacing=0.18, handletextpad=0.35)
    ax_sp.text(0.98, 0.96, r"Identical $E(k),\,\mathcal{I}_2$", transform=ax_sp.transAxes,
               ha="right", va="top", fontsize=6.5, color=C_INK)

    # =======================================================================
    # PANEL (b): Modal decomposition u_hat(k) = A(k) d(k) (true Euclidean)
    # =======================================================================
    ax_b = fig.add_axes([0.362, 0.045, 0.238, 0.845])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 16.8)
    ax_b.set_aspect("equal")
    ax_b.axis("off")

    ax_b.text(5.0, 15.95, r"$\widehat{\boldsymbol{u}}(\boldsymbol{k}) = A(\boldsymbol{k})\,\boldsymbol{d}(\boldsymbol{k})$",
              fontsize=7.6, ha="center", va="center", color=C_INK)

    cx, cy = 5.0, 9.95
    R_ref = 3.55
    ax_b.plot([cx - 4.2, cx + 4.2], [cy, cy], color="#D4D4D4", lw=0.55, zorder=1)
    ax_b.plot([cx, cx], [cy - 4.2, cy + 4.2], color="#D4D4D4", lw=0.55, zorder=1)
    ax_b.add_patch(Circle((cx, cy), R_ref, fill=False, ec="#CCCCCC", lw=0.65, ls=":", zorder=1))

    th = np.linspace(0, 2 * np.pi, 240)
    d_ref = np.array([3.05, 1.14 + 1.95j])
    u_ref = np.real(d_ref[:, None] * np.exp(1j * th[None, :]))
    ax_b.plot(cx + u_ref[0], cy + u_ref[1], color=C_PURP, lw=1.25, zorder=3)

    th_pts = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    for tval in th_pts:
        uv = np.real(d_ref * np.exp(1j * tval))
        ax_b.add_patch(FancyArrowPatch(
            (cx, cy), (cx + uv[0], cy + uv[1]),
            arrowstyle="-|>", mutation_scale=5.0, lw=0.75,
            color="#9A9A9A", shrinkA=0, shrinkB=0, zorder=2,
        ))
    u0_nat = np.real(d_ref)
    u0_scr = np.real(d_ref * np.exp(1j * np.deg2rad(120.0)))
    ax_b.add_patch(FancyArrowPatch(
        (cx, cy), (cx + u0_nat[0], cy + u0_nat[1]),
        arrowstyle="-|>", mutation_scale=6.5, lw=1.25,
        color=C_CHAR, shrinkA=0, shrinkB=0, zorder=4,
    ))
    ax_b.add_patch(FancyArrowPatch(
        (cx, cy), (cx + u0_scr[0], cy + u0_scr[1]),
        arrowstyle="-|>", mutation_scale=6.8, lw=1.35,
        color=C_PURP, shrinkA=0, shrinkB=0, zorder=5,
    ))
    ax_b.add_patch(FancyArrowPatch(
        (cx + 0.62 * u0_nat[0], cy + 0.62 * u0_nat[1]),
        (cx + 0.62 * u0_scr[0], cy + 0.62 * u0_scr[1]),
        arrowstyle="-|>", connectionstyle="arc3,rad=0.45",
        mutation_scale=5.5, lw=0.85, color=C_PURP, zorder=5,
    ))
    ax_b.plot(cx, cy, marker="o", ms=2.4, color=C_INK, zorder=6)

    ax_b.text(cx + 4.15, cy + 0.35, r"$u_x$", fontsize=6.4, ha="right", va="bottom", color=C_INK)
    ax_b.text(cx + 0.32, cy + 4.15, r"$u_y$", fontsize=6.4, ha="left", va="top", color=C_INK)
    ax_b.text(cx - 0.15, cy + 2.55, r"$\zeta_{\boldsymbol{k}}$", fontsize=7.0,
              ha="center", va="center", color=C_INK)
    ax_b.text(0.85, cy + 4.05, r"$\perp\boldsymbol{k}$ plane", fontsize=6.4,
              style="italic", ha="left", va="top", color=C_INK)

    ax_b.text(5.0, 3.70, r"Norm $A$: modal energy ($E_{\boldsymbol{k}}=A^2$)",
              fontsize=6.6, ha="center", va="center", color=C_INK)
    ax_b.text(5.0, 2.35, r"Direction $\boldsymbol{d}$: phase & polarisation",
              fontsize=6.6, ha="center", va="center", color=C_INK)
    ax_b.text(5.0, 0.95, r"Haar $\zeta_{\boldsymbol{k}}\in U(1)$: same $A,\mathcal{I}_2$; $\mathbb{E}_{\mathrm{H}}[\Pi_\ell]=0$",
              fontsize=6.3, style="italic", ha="center", va="center", color=C_INK)

    # =======================================================================
    # PANEL (c): 2x2 Crossed-Reconstruction Matrix
    # =======================================================================
    ax_c = fig.add_axes([0.616, 0.045, 0.374, 0.845])
    ax_c.set_xlim(0.0, 10.4)
    ax_c.set_ylim(0.0, 10.0)
    ax_c.axis("off")

    ax_c.text(6.10, 9.40, r"Complex direction $\boldsymbol{d}$", fontsize=6.8,
              style="italic", ha="center", va="center", color=C_INK)
    ax_c.text(4.10, 8.60, r"Initial $\boldsymbol{d}_{\mathrm{SCR}}(0)$",
              fontsize=6.9, fontweight="bold", ha="center", va="center", color=C_INK)
    ax_c.text(8.15, 8.60, r"Evolved $\boldsymbol{d}_{\mathrm{NL}}(t)$",
              fontsize=6.9, fontweight="bold", ha="center", va="center", color=C_INK)

    ax_c.text(0.28, 4.75, r"Modal norm $A$", fontsize=6.7, style="italic",
              ha="center", va="center", rotation=90, color=C_INK)
    ax_c.text(1.38, 6.50, r"Initial" + "\n" + r"$A(0)$",
              fontsize=6.7, fontweight="bold", ha="center", va="center", color=C_INK)
    ax_c.text(1.38, 2.95, r"Evolved" + "\n" + r"$A_{\mathrm{NL}}(t)$",
              fontsize=6.7, fontweight="bold", ha="center", va="center", color=C_INK)

    cols_x = [4.10, 8.15]
    rows_y = [6.50, 2.95]
    cw, ch = 3.65, 3.05

    cells = [
        (0, 0, "SCR",     r"$A(0)\,\boldsymbol{d}_{\mathrm{SCR}}(0)$", "init", "scr", "#F8F7FA", C_PURP),
        (0, 1, "Crossed", r"$A(0)\,\boldsymbol{d}_{\mathrm{NL}}(t)$",  "init", "nl",  "#F5F9F7", C_GREEN),
        (1, 0, "FRZ",     r"$A_{\mathrm{NL}}(t)\,\boldsymbol{d}_{\mathrm{SCR}}(0)$", "evol", "scr", "#F8F7FA", C_PURP),
        (1, 1, "NL",      r"$A_{\mathrm{NL}}(t)\,\boldsymbol{d}_{\mathrm{NL}}(t)$",  "evol", "nl",  "#F5F9F7", C_GREEN),
    ]

    for r_i, c_i, title, formula, n_lvl, d_knd, bg, ec in cells:
        x_c, y_c = cols_x[c_i], rows_y[r_i]
        ax_c.add_patch(Rectangle(
            (x_c - cw / 2, y_c - ch / 2), cw, ch,
            facecolor=bg, edgecolor=ec, lw=0.85, zorder=2
        ))
        ax_c.text(x_c, y_c + 1.05, title, fontsize=7.4, fontweight="bold",
                  ha="center", va="center", color=C_INK, zorder=5)
        draw_mini_glyph(ax_c, x_c, y_c - 0.02, n_lvl, d_knd, c_green=C_GREEN, c_purp=C_PURP)
        ax_c.text(x_c, y_c - 1.08, formula, fontsize=6.6,
                  ha="center", va="center", color=C_INK, zorder=5)

    ax_c.add_patch(FancyArrowPatch(
        (5.68, 5.18), (6.58, 4.28),
        arrowstyle="-|>", mutation_scale=7.5, lw=1.1,
        color=C_INK, shrinkA=0, shrinkB=0, zorder=7,
    ))
    ax_c.text(6.13, 4.73, "NS", fontsize=6.3, fontweight="bold",
              ha="center", va="center", color=C_INK,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.7), zorder=8)

    ax_c.text(6.10, 0.56, r"Bar: modal energy $A^2$; ellipse: transverse $\boldsymbol{d}$",
              fontsize=6.4, style="italic", ha="center", va="center", color=C_INK)

    fig.savefig(out_pdf, facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out_png, dpi=600, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "figures",
    )
    ap.add_argument("--font-dir", type=Path, default=None)
    ap.add_argument("--require-tnr", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    font_used = configure_fonts(args.font_dir, args.require_tnr)
    out_pdf = args.out_dir / "Fig1_Advisor_Matrix.pdf"
    out_png = args.out_dir / "Fig1_Advisor_Matrix.png"
    build_figure(out_pdf, out_png)
    print(f"Font embedded: {font_used}")
    print(f"Wrote: {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
