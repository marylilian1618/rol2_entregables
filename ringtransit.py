"""
ringtransit.py  --  Modelo de transito con y sin anillos (Rol 2)
================================================================

Proyecto: "Empirically calibrated detection limits for exoplanetary rings
in TESS photometry".

Modelo
------
* Estrella: disco con oscurecimiento al limbo cuadratico (u1, u2), R* = 1.
* Planeta: disco opaco de radio k = Rp/R*.
* Anillo: anulo plano, visto en proyeccion como una elipse centrada en el
  planeta.  Parametros (todos en el sistema del cielo):
      r_in, r_out : radios interno/externo en unidades de Rp
      incl_ring   : inclinacion aparente del anillo [grados].
                    0 = visto de frente (circulo), 90 = de canto (linea).
                    cociente de ejes  b/a = cos(incl_ring)
      theta_ring  : angulo de posicion del eje mayor proyectado, medido
                    desde la direccion de movimiento del planeta [grados]
      tau         : profundidad optica NORMAL al plano del anillo.
                    Opacidad proyectada alpha = 1 - exp(-tau / cos(incl_ring))
                    (camino oblicuo; se acota cos >= 0.02)
* Orbita circular: P, t0, b (parametro de impacto), a/R* (o densidad estelar).

Integracion
-----------
Sin anillos : integral radial semianalitica (exacta salvo cuadratura).
Con anillos : malla 2D en el marco del planeta con bordes suavizados
              (anti-aliasing por distancia con signo) para que la curva no
              tenga "ruido de pixel" por debajo de ~1e-6.

Ignora: grosor vertical del anillo, dispersion hacia adelante (forward
scattering), sombras, luz del anillo y excentricidad.  Ver README.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

G_CGS = 6.674e-8          # cm^3 g^-1 s^-2
RHO_SUN = 1.41            # g cm^-3
DAY = 86400.0


# --------------------------------------------------------------------------
# Parametros
# --------------------------------------------------------------------------
@dataclass
class TransitParams:
    # Orbita / planeta
    t0: float = 0.0            # [d] tiempo de transito central
    per: float = 10.0          # [d] periodo
    rp: float = 0.06           # Rp / R*
    b: float = 0.3             # parametro de impacto
    rho_star: float = 1.0      # densidad estelar [rho_sun]
    a_rs: float | None = None  # a / R* (si None se deriva de per y rho_star)
    u1: float = 0.40           # limb darkening cuadratico (TESS, tipo G)
    u2: float = 0.25
    # Anillo
    rings: bool = False
    r_in: float = 1.4          # [Rp]
    r_out: float = 2.2         # [Rp]
    incl_ring: float = 60.0    # [deg] 0 = frente, 90 = canto
    theta_ring: float = 20.0   # [deg]
    tau: float = 1.0           # profundidad optica normal

    def to_dict(self):
        return asdict(self)

    def a_over_rs(self) -> float:
        if self.a_rs is not None:
            return float(self.a_rs)
        return scaled_semimajor_axis(self.per, self.rho_star)


def scaled_semimajor_axis(per_days: float, rho_star_solar: float = 1.0) -> float:
    """a/R* = (G rho P^2 / 3 pi)^(1/3) para orbita circular (Mp << M*)."""
    rho = rho_star_solar * RHO_SUN
    return (G_CGS * rho * (per_days * DAY) ** 2 / (3.0 * np.pi)) ** (1.0 / 3.0)


def ring_opacity(tau: float, incl_ring: float) -> float:
    """Opacidad proyectada alpha a partir de tau normal e inclinacion."""
    c = max(np.cos(np.radians(incl_ring)), 0.02)
    return float(1.0 - np.exp(-tau / c))


# --------------------------------------------------------------------------
# Geometria orbital
# --------------------------------------------------------------------------
def sky_position(t, p: TransitParams):
    """Posicion (x, y) del planeta en el cielo [R*] y bandera 'delante'."""
    a = p.a_over_rs()
    phase = 2.0 * np.pi * (np.asarray(t, float) - p.t0) / p.per
    x = a * np.sin(phase)
    y = p.b * np.cos(phase)          # b = a cos(i_orb)
    front = np.cos(phase) > 0.0
    return x, y, front


# --------------------------------------------------------------------------
# Intensidad estelar
# --------------------------------------------------------------------------
def _intensity(s, u1, u2):
    """Intensidad radial normalizada para que la integral sobre el disco = 1."""
    mu = np.sqrt(np.clip(1.0 - np.minimum(s, 1.0) ** 2, 0.0, 1.0))
    I = 1.0 - u1 * (1.0 - mu) - u2 * (1.0 - mu) ** 2
    return I / (np.pi * (1.0 - u1 / 3.0 - u2 / 6.0))


# --------------------------------------------------------------------------
# Modelo SIN anillos (integral radial)
# --------------------------------------------------------------------------
_NQ = 400
_s = (np.arange(_NQ) + 0.5) / _NQ
_NODE = 0.5 * (1.0 - np.cos(np.pi * _s))                 # agrupa en los extremos
_WGT = 0.5 * np.pi * np.sin(np.pi * _s) / _NQ            # dr/ds * ds


def _blocked_one(d, k, u1, u2):
    """Flujo bloqueado por un disco opaco de radio k a distancia d del centro."""
    if d >= 1.0 + k:
        return 0.0
    total = 0.0
    # Tramo A: anillos estelares totalmente cubiertos (solo si k > d)
    r_lo = abs(d - k)
    if k > d:
        r = _NODE * (k - d)
        w = _WGT * (k - d)
        total += np.sum(2.0 * np.pi * r * _intensity(r, u1, u2) * w)
    # Tramo B: anillos parcialmente cubiertos
    r_hi = min(1.0, d + k)
    if r_hi > r_lo:
        r = r_lo + _NODE * (r_hi - r_lo)
        w = _WGT * (r_hi - r_lo)
        if d > 0:
            c = (r * r + d * d - k * k) / (2.0 * r * d)
            arc = 2.0 * r * np.arccos(np.clip(c, -1.0, 1.0))
        else:
            arc = 2.0 * np.pi * r * (r <= k)
        total += np.sum(arc * _intensity(r, u1, u2) * w)
    return total


def transit_flux_noring(t, p: TransitParams, exp_time=None, supersample=1):
    """Curva de luz normalizada SIN anillos."""
    t = np.asarray(t, float)
    return _apply_supersampling(t, p, exp_time, supersample, _flux_noring_inst)


def _flux_noring_inst(t, p):
    x, y, front = sky_position(t, p)
    d = np.hypot(x, y)
    flux = np.ones_like(d)
    idx = np.where(front & (d < 1.0 + p.rp))[0]
    for i in idx:
        flux[i] = 1.0 - _blocked_one(d[i], p.rp, p.u1, p.u2)
    return flux


# --------------------------------------------------------------------------
# Modelo CON anillos (malla 2D con anti-aliasing)
# --------------------------------------------------------------------------
def _blocked_ring_one(xp, yp, k, p: TransitParams, alpha, npix):
    W = k * max(p.r_out, 1.0) * 1.03                # semianchura de la malla [R*]
    dx = 2.0 * W / npix
    g = (np.arange(npix) + 0.5) * dx - W
    u, v = np.meshgrid(g, g, indexing="xy")

    # estrella (con borde suavizado)
    s = np.hypot(xp + u, yp + v)
    cov_star = np.clip(0.5 - (s - 1.0) / dx, 0.0, 1.0)
    if not cov_star.any():
        return 0.0
    I = _intensity(s, p.u1, p.u2)

    # planeta opaco
    cov_p = np.clip(0.5 - (np.hypot(u, v) - k) / dx, 0.0, 1.0)

    # anillo (elipse rotada)
    th = np.radians(p.theta_ring)
    ci = max(np.cos(np.radians(p.incl_ring)), 1e-3)
    a_ = u * np.cos(th) + v * np.sin(th)
    b_ = -u * np.sin(th) + v * np.cos(th)
    e = np.sqrt(a_ ** 2 + (b_ / ci) ** 2) + 1e-12
    grad = np.sqrt((a_ / e) ** 2 + (b_ / (e * ci * ci)) ** 2) + 1e-12
    R_out, R_in = p.r_out * k, p.r_in * k
    cov_out = np.clip(0.5 - (e - R_out) / (grad * dx), 0.0, 1.0)
    cov_in = np.clip(0.5 + (e - R_in) / (grad * dx), 0.0, 1.0)
    cov_ring = np.clip(cov_out + cov_in - 1.0, 0.0, 1.0)

    trans = (1.0 - cov_p) * (1.0 - alpha * cov_ring)
    return float(np.sum(I * cov_star * (1.0 - trans)) * dx * dx)


def _flux_ring_inst(t, p, npix=241):
    x, y, front = sky_position(t, p)
    k = p.rp
    reach = 1.0 + k * max(p.r_out, 1.0) * 1.45        # margen por proyeccion
    d = np.hypot(x, y)
    alpha = ring_opacity(p.tau, p.incl_ring)
    flux = np.ones_like(d)
    for i in np.where(front & (d < reach))[0]:
        flux[i] = 1.0 - _blocked_ring_one(x[i], y[i], k, p, alpha, npix)
    return flux


def transit_flux(t, p: TransitParams, exp_time=None, supersample=1, npix=241):
    """Curva de luz normalizada; con anillos si p.rings, si no sin anillos."""
    t = np.asarray(t, float)
    if p.rings:
        return _apply_supersampling(t, p, exp_time, supersample,
                                    lambda tt, pp: _flux_ring_inst(tt, pp, npix))
    return transit_flux_noring(t, p, exp_time, supersample)


def _apply_supersampling(t, p, exp_time, supersample, fn):
    if exp_time is None or supersample <= 1:
        return fn(t, p)
    off = (np.arange(supersample) + 0.5) / supersample - 0.5
    tt = (t[:, None] + off[None, :] * exp_time).ravel()
    return fn(tt, p).reshape(len(t), supersample).mean(axis=1)


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------
def transit_duration(p: TransitParams) -> float:
    """Duracion total T14 (dias) del disco planetario (sin anillo)."""
    a = p.a_over_rs()
    arg = np.sqrt(max((1 + p.rp) ** 2 - p.b ** 2, 0.0)) / a
    return p.per / np.pi * np.arcsin(min(arg, 1.0))


def ring_extent_duration(p: TransitParams) -> float:
    """Duracion total de la señal si el anillo se extiende a r_out * Rp (aprox.)."""
    q = TransitParams(**{**p.to_dict(), "rp": p.rp * p.r_out})
    return transit_duration(q)


def physical_checks(p: TransitParams, mp_mjup: float = 1.0, mstar_msun: float = 1.0,
                    rho_ring_over_rho_p: float = 1.0):
    """Chequeos de plausibilidad fisica del anillo.

    Devuelve dict con: limite de Roche (en Rp), radio de Hill (en Rp) y banderas.
    """
    a = p.a_over_rs()
    mp_over_ms = mp_mjup * 9.545e-4 / mstar_msun
    hill_rs = a * (mp_over_ms / 3.0) ** (1.0 / 3.0)
    hill_rp = hill_rs / p.rp
    roche_rp = 2.456 * rho_ring_over_rho_p ** (-1.0 / 3.0) * 1.0
    return dict(
        roche_limit_rp=roche_rp,
        hill_radius_rp=hill_rp,
        stable_hill=bool(p.r_out <= 0.5 * hill_rp),
        inside_roche=bool(p.r_out <= roche_rp),
        r_in_lt_r_out=bool(p.r_in < p.r_out),
    )


def fit_noring(t, flux, p_true: TransitParams, exp_time=None, supersample=1):
    """Ajusta el modelo SIN anillos (rp, b, t0, rho_star) a una curva dada.

    Se fijan P y los coeficientes de limb darkening.  Devuelve (params, modelo).
    Sirve para construir la señal residual = datos - mejor ajuste sin anillos.
    """
    from scipy.optimize import least_squares

    def build(theta):
        q = TransitParams(**p_true.to_dict())
        q.rings = False
        q.a_rs = None
        q.rp, q.b, q.t0, q.rho_star = theta[0], abs(theta[1]), theta[2], np.exp(theta[3])
        return q

    def resid(theta):
        q = build(theta)
        return transit_flux_noring(t, q, exp_time, supersample) - flux

    # semilla: la profundidad con anillo es mayor, asi que partimos de rp ~ sqrt(depth)
    depth = max(1.0 - np.min(flux), 1e-6)
    th0 = [np.sqrt(depth), min(p_true.b, 0.9), p_true.t0, np.log(p_true.rho_star)]
    lo = [0.2 * th0[0], 0.0, p_true.t0 - 0.2, np.log(0.02)]
    hi = [3.0 * th0[0] + 0.05, 1.2, p_true.t0 + 0.2, np.log(60.0)]
    sol = least_squares(resid, th0, bounds=(lo, hi), x_scale=[0.01, 0.1, 0.01, 0.3])
    q = build(sol.x)
    return q, transit_flux_noring(t, q, exp_time, supersample)
