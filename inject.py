"""
inject.py -- inyeccion de transitos (con/sin anillos) en curvas de luz TESS procesadas.

Uso con curvas REALES (salida del Rol 1):
    from inject import load_lightcurve, inject
    t, f, e = load_lightcurve("tic12345_processed.csv")   # o .fits / .npz
    f_inj, meta = inject(t, f, e, params, exp_time=2/1440, supersample=1)

Formatos de entrada: CSV (time,flux[,flux_err]), NPZ (time,flux,flux_err) o
FITS de lightkurve.  El flujo debe estar normalizado (~1) y ya aplanado.
La inyeccion es multiplicativa:  F_inj = F_obs * M(t).
"""
from __future__ import annotations

import numpy as np

from ringtransit import TransitParams, transit_flux, transit_flux_noring, transit_duration


def load_lightcurve(path):
    path = str(path)
    if path.endswith(".csv"):
        a = np.genfromtxt(path, delimiter=",", names=True)
        e = a["flux_err"] if "flux_err" in a.dtype.names else np.full(len(a), np.nan)
        t, f = a["time"], a["flux"]
    elif path.endswith(".npz"):
        z = np.load(path)
        t, f = z["time"], z["flux"]
        e = z["flux_err"] if "flux_err" in z else np.full(len(t), np.nan)
    else:
        import lightkurve as lk
        lc = lk.read(path).remove_nans().normalize()
        t = lc.time.value
        f = lc.flux.value
        e = lc.flux_err.value
    m = np.isfinite(t) & np.isfinite(f)
    return t[m], f[m], e[m]


def choose_t0(t, per, rng, min_transits=2):
    """Elige t0 para que haya >= min_transits transitos con datos."""
    span = t.max() - t.min()
    for _ in range(500):
        t0 = t.min() + rng.uniform(0.0, per)
        centers = t0 + per * np.arange(int(span / per) + 2)
        centers = centers[(centers > t.min()) & (centers < t.max())]
        good = 0
        for c in centers:
            if np.sum(np.abs(t - c) < 0.35 * per ** 0.33) > 30:
                good += 1
        if good >= min_transits:
            return float(t0)
    return float(t.min() + per / 2)


def inject(t, f, e, params: TransitParams, exp_time=None, supersample=1, npix=241):
    """Devuelve (flujo inyectado, dict con modelo y metadatos)."""
    model = transit_flux(t, params, exp_time, supersample, npix)
    ctrl = TransitParams(**{**params.to_dict(), "rings": False})
    model_noring = transit_flux_noring(t, ctrl, exp_time, supersample)
    f_inj = f * model
    meta = dict(
        model=model,
        model_noring_same_rp=model_noring,
        depth_ppm=float((1.0 - model.min()) * 1e6),
        n_in_transit=int(np.sum(model < 1.0)),
        t14_planet_d=float(transit_duration(params)),
    )
    return f_inj, meta
