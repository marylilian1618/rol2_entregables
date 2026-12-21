"""make_figures.py -- figuras del Rol 2 (png en figures/)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ringtransit import TransitParams, transit_flux, transit_flux_noring

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.facecolor": "white", "axes.facecolor": "white",
    "legend.frameon": False,
})
os.makedirs("figures", exist_ok=True)
cat = pd.read_csv("pilot_catalog.csv")


def params_from_row(r):
    keys = ["t0", "per", "rp", "b", "rho_star", "u1", "u2", "r_in", "r_out",
            "incl_ring", "theta_ring", "tau"]
    return TransitParams(rings=bool(r["has_rings"]), **{k: float(r[k]) for k in keys})


# ---------------------------------------------------------------- Fig 1
rings = cat[cat.has_rings == 1].sort_values("snr_residual").reset_index(drop=True)
picks = [rings.iloc[int(len(rings) * q)] for q in (0.25, 0.6, 0.95)]
fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex="col",
                         gridspec_kw=dict(height_ratios=[2, 1.2], hspace=0.08))
for j, r in enumerate(picks):
    z = np.load(f"pilot_bank/signal_{int(r['id']):03d}.npz", allow_pickle=True)
    p = params_from_row(r)
    t = z["time"]
    ph = ((t - p.t0 + p.per / 2) % p.per - p.per / 2) * 24.0        # horas
    o = np.argsort(ph)
    q = TransitParams(**{**p.to_dict(), "rings": False})
    f_no = transit_flux_noring(t, q)
    half = max(5.0, 1.25 * p.r_out * p.rp * p.per / np.pi / p.a_over_rs() * 24 * 1.1 + 3)
    w = np.abs(ph[o]) < half
    ax = axes[0, j]
    ax.plot(ph[o][w], (f_no[o][w] - 1) * 1e6 / 1e4, color=BLUE, lw=2, label="sin anillos (mismo Rp)")
    ax.plot(ph[o][w], (z["model_true"][o][w] - 1) * 1e6 / 1e4, color=ORANGE, lw=2, label="con anillos")
    ax.set_title(f"#{int(r['id'])}  τ={r['tau']:.2f}  i$_r$={r['incl_ring']:.0f}°  "
                 f"r$_{{out}}$={r['r_out']:.1f} Rp", fontsize=10, color=INK)
    if j == 0:
        ax.set_ylabel("Δflujo [%]")
        ax.legend(loc="lower left", fontsize=9)
    ax = axes[1, j]
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.plot(ph[o][w], z["residual_true"][o][w] * 1e6, color=AQUA, lw=2)
    ax.set_xlabel("horas desde mitad del tránsito")
    if j == 0:
        ax.set_ylabel("residuo [ppm]")
    ax.text(0.97, 0.06, f"S/N residual = {r['snr_residual']:.1f}", transform=ax.transAxes,
            ha="right", fontsize=9, color=INK)
fig.suptitle("Tránsito sin anillos, con anillos y señal residual (ajuste sin anillos con Rp, b, t0, ρ* libres)",
             fontsize=11, y=0.97)
fig.savefig("figures/fig1_comparacion_transitos.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Fig 2
base = TransitParams(t0=0.0, per=10.0, rp=0.06, b=0.3, rho_star=1.0, rings=True,
                     r_in=1.3, r_out=2.2, incl_ring=50.0, theta_ring=30.0, tau=0.7)
tt = np.linspace(-0.55, 0.55, 301)
f0 = transit_flux(tt, base)
var = [("r_in", "r$_{in}$ [Rp]", 1.2, 1.9), ("r_out", "r$_{out}$ [Rp]", 1.6, 2.6),
       ("incl_ring", "i$_{ring}$ [°]", 20, 75), ("theta_ring", "θ$_{ring}$ [°]", 0, 90),
       ("tau", "τ normal", 0.15, 2.5), ("rp", "Rp/R*", 0.05, 0.07)]
fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
for ax, (k, lab, lo, hi) in zip(axes.ravel(), var):
    for val, c in ((lo, BLUE), (hi, ORANGE)):
        q = TransitParams(**{**base.to_dict(), k: val})
        ax.plot(tt * 24, (transit_flux(tt, q) - f0) * 1e6, color=c, lw=2, label=f"{lab} = {val:g}")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(f"variar {lab}", fontsize=10); ax.set_xlim(-5, 5)
    ax.legend(fontsize=8, loc="best")
    if k in ("r_in", "tau"):
        ax.set_ylabel("F − F$_{base}$ [ppm]")
for ax in axes[1]:
    ax.set_xlabel("horas desde mitad del tránsito")
fig.suptitle("Sensibilidad: cada parámetro cambia la señal (base: Rp/R*=0.06, r_in=1.3, r_out=2.2, "
             "i=50°, θ=30°, τ=0.7)", fontsize=11, y=0.99)
fig.tight_layout()
fig.savefig("figures/fig2_sensibilidad_parametros.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Fig 3
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, (k, lab) in zip(axes, [("tau", "τ normal"), ("incl_ring", "i$_{ring}$ [°]"),
                               ("r_out", "r$_{out}$ [Rp]")]):
    ax.scatter(rings[k], rings["snr_residual"], s=36, color=BLUE, edgecolor="white", lw=1.2)
    ax.axhline(5, color=ORANGE, lw=1.5, ls="--")
    ax.set_xlabel(lab)
    if k == "tau":
        ax.set_xscale("log")
        ax.set_ylabel("S/N de la señal residual")
        ax.text(0.98, 5.4, "S/N = 5", color=INK, ha="right", fontsize=9,
                transform=ax.get_yaxis_transform())
fig.suptitle("Banco piloto (48 señales con anillos, curvas base SINTÉTICAS): "
             "visibilidad del anillo tras el mejor ajuste sin anillos", fontsize=11, y=1.02)
fig.tight_layout()
fig.savefig("figures/fig3_banco_piloto_snr.png", dpi=180, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Fig 4
r = picks[2]
z = np.load(f"pilot_bank/signal_{int(r['id']):03d}.npz", allow_pickle=True)
fig, ax = plt.subplots(figsize=(12, 3.4))
ax.plot(z["time"], z["flux_base"], ".", ms=1.5, color="#b8b8b8", label="curva base (sintética)")
ax.plot(z["time"], z["flux_injected"], ".", ms=1.5, color=ORANGE, label="con señal inyectada")
ax.set_xlabel("tiempo [d]"); ax.set_ylabel("flujo normalizado")
ax.legend(loc="lower right", markerscale=6)
ax.set_title(f"Ejemplo de inyección (señal #{int(r['id'])})", fontsize=10)
fig.savefig("figures/fig4_ejemplo_inyeccion.png", dpi=180, bbox_inches="tight")
print("figuras OK")
