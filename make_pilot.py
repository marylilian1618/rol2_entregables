"""
make_pilot.py -- construye el banco piloto de señales inyectadas.

IMPORTANTE: en este entorno no hay acceso a MAST, asi que las curvas de luz
"base" son SUSTITUTOS SINTETICOS (ruido blanco + ruido rojo OU, cadencia de
2 min, 1 hueco de orbita).  Para el banco definitivo basta pasar las curvas
reales procesadas con --lc-dir (CSV/NPZ/FITS); el resto del pipeline no cambia.

    python make_pilot.py                       # banco sintetico (n=48+12)
    python make_pilot.py --lc-dir ruta/curvas  # inyecta en curvas reales
"""
import argparse
import csv
import glob
import os
from multiprocessing import Pool

import numpy as np

from inject import inject, load_lightcurve, choose_t0
from param_space import sample
from ringtransit import TransitParams, fit_noring, transit_flux_noring, transit_flux

CAD = 2.0 / 1440.0     # 2 min en dias
OUT = "pilot_bank"


def synthetic_lightcurve(rng, sigma_ppm):
    t = np.arange(0.0, 27.4, CAD)
    t = t[(t < 13.2) | (t > 14.3)]                         # hueco de orbita
    n = len(t)
    # ruido rojo (OU) tras aplanado: tau ~ 0.4 d, amplitud ~ 0.15 sigma_blanco*3
    tau = 0.4
    a = np.exp(-CAD / tau)
    red = np.zeros(n)
    amp = 120e-6
    for i in range(1, n):
        red[i] = a * red[i - 1] + np.sqrt(1 - a * a) * amp * rng.normal()
    white = rng.normal(0.0, sigma_ppm * 1e-6, n)
    flux = 1.0 + red + white
    err = np.full(n, sigma_ppm * 1e-6)
    return t, flux, err


def build_one(args):
    idx, vals, ring, seed, lc_path = args
    rng = np.random.default_rng(seed)
    if lc_path is None:
        sigma = float(np.exp(rng.uniform(np.log(250), np.log(1200))))
        t, f, e = synthetic_lightcurve(rng, sigma)
        lc_src = "synthetic"
    else:
        t, f, e = load_lightcurve(lc_path)
        sigma = float(np.nanmedian(e) * 1e6) if np.isfinite(e).any() else float(np.std(f) * 1e6)
        lc_src = os.path.basename(lc_path)
    vals = dict(vals)
    vals["t0"] = choose_t0(t, vals["per"], rng)
    p = TransitParams(rings=ring, **vals)
    f_inj, meta = inject(t, f, e, p, exp_time=CAD)

    # mejor ajuste SIN anillos al transito inyectado (noiseless) -> señal residual
    model = meta["model"]
    sel = np.zeros_like(t, bool)
    for c in p.t0 + p.per * np.arange(-2, int((t.max() - p.t0) / p.per) + 2):
        sel |= np.abs(t - c) < 0.5 * max(1.0, 1.2 * p.per ** 0.33)
    best, m_fit = fit_noring(t[sel], model[sel], p)
    m_fit_full = transit_flux_noring(t, best)
    resid = model - m_fit_full                       # señal del anillo no absorbida
    snr = float(np.sqrt(np.sum((resid / (sigma * 1e-6)) ** 2)))

    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(
        f"{OUT}/signal_{idx:03d}.npz", time=t, flux_base=f, flux_injected=f_inj,
        flux_err=e, model_true=model, model_noring_bestfit=m_fit_full,
        residual_true=resid, params=np.array(list(p.to_dict().items()), dtype=object))
    row = dict(id=idx, has_rings=int(ring), lc_source=lc_src, sigma_ppm=round(sigma, 1),
               depth_ppm=round(meta["depth_ppm"], 1),
               resid_rms_in_transit_ppm=round(float(np.sqrt(np.mean(resid[sel] ** 2)) * 1e6), 2),
               resid_max_ppm=round(float(np.max(np.abs(resid)) * 1e6), 1),
               snr_residual=round(snr, 2),
               n_transits=int(len(np.unique(np.round((t[model < 1] - p.t0) / p.per)))),
               fit_rp=round(best.rp, 5), fit_b=round(best.b, 3),
               fit_rho=round(best.rho_star, 3))
    row.update({k: (round(v, 5) if isinstance(v, float) else v)
                for k, v in p.to_dict().items() if k != "a_rs"})
    row["a_rs"] = round(p.a_over_rs(), 3)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rings", type=int, default=48)
    ap.add_argument("--n-controls", type=int, default=12)
    ap.add_argument("--lc-dir", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--procs", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    lcs = sorted(glob.glob(os.path.join(a.lc_dir, "*"))) if a.lc_dir else []
    vals_r = sample(a.n_rings, seed=a.seed)
    vals_c = sample(a.n_controls, seed=a.seed + 1)
    jobs = []
    for i, v in enumerate(vals_r + vals_c):
        ring = i < a.n_rings
        lc = lcs[i % len(lcs)] if lcs else None
        jobs.append((i, v, ring, a.seed * 1000 + i, lc))
    with Pool(a.procs) as pool:
        rows = pool.map(build_one, jobs)
    rows.sort(key=lambda r: r["id"])
    with open("pilot_catalog.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} señales -> {OUT}/ + pilot_catalog.csv")


if __name__ == "__main__":
    main()
