"""Validacion del modelo (Rol 2).  Ejecutar:  python test_model.py"""
import numpy as np
import batman

from ringtransit import TransitParams, transit_flux, transit_flux_noring, ring_opacity

rng = np.random.default_rng(1)
ok = True


def report(name, value, tol, unit=""):
    global ok
    passed = value < tol
    ok &= passed
    print(f"[{'OK ' if passed else 'FAIL'}] {name}: {value:.2e}{unit}  (tol {tol:.0e})")


# 1) Sin anillos vs batman (Mandel & Agol) -------------------------------
p = TransitParams(t0=0.0, per=8.0, rp=0.08, b=0.4, rho_star=1.1, u1=0.4, u2=0.25)
t = np.linspace(-0.4, 0.4, 2001)
pb = batman.TransitParams()
pb.t0, pb.per, pb.rp, pb.a, pb.inc = 0.0, p.per, p.rp, p.a_over_rs(), \
    np.degrees(np.arccos(p.b / p.a_over_rs()))
pb.ecc, pb.w, pb.u, pb.limb_dark = 0.0, 90.0, [p.u1, p.u2], "quadratic"
ref = batman.TransitModel(pb, t).light_curve(pb)
mine = transit_flux_noring(t, p)
report("sin anillos vs batman (max |dF|)", np.max(np.abs(mine - ref)), 5e-7)

# 2) Anillo de frente, opaco, r_in ~ 1: equivale a un disco de radio r_out*Rp
p2 = TransitParams(t0=0.0, per=8.0, rp=0.05, b=0.2, rho_star=1.0, rings=True,
                   r_in=1.0, r_out=2.0, incl_ring=0.0, theta_ring=0.0, tau=30.0)
disc = TransitParams(**{**p2.to_dict(), "rp": 0.10, "rings": False})
t2 = np.linspace(-0.45, 0.45, 301)
f_ring = transit_flux(t2, p2)
f_disc = transit_flux_noring(t2, disc)
report("anillo opaco de frente vs disco equivalente (max |dF|)",
       np.max(np.abs(f_ring - f_disc)), 2e-5)

# 3) Anillo transparente (tau -> 0) == sin anillos
p3 = TransitParams(**{**p2.to_dict(), "tau": 1e-8, "incl_ring": 50.0, "rp": 0.05})
noring = TransitParams(**{**p3.to_dict(), "rings": False})
report("tau->0 vs sin anillos (max |dF|)",
       np.max(np.abs(transit_flux(t2, p3) - transit_flux_noring(t2, noring))), 2e-5)

# 4) Convergencia con la resolucion de la malla
p4 = TransitParams(t0=0.0, per=8.0, rp=0.06, b=0.3, rings=True, r_in=1.3, r_out=2.3,
                   incl_ring=65.0, theta_ring=35.0, tau=0.8)
t4 = np.linspace(-0.5, 0.5, 121)
lo = transit_flux(t4, p4, npix=161)
hi = transit_flux(t4, p4, npix=641)
mid = transit_flux(t4, p4, npix=241)
report("convergencia malla 241 vs 641 (max |dF|)", np.max(np.abs(mid - hi)), 3e-5)
report("convergencia malla 161 vs 641 (max |dF|)", np.max(np.abs(lo - hi)), 1e-4)

# 5) Conservacion: fuera de transito flujo = 1 exactamente; nunca > 1
t5 = np.linspace(-4, 4, 4001)
f5 = transit_flux(t5, p4)
report("flujo maximo - 1 (nunca > 1)", max(f5.max() - 1.0, 0.0), 1e-12)

# 6) Sensibilidad: la señal cambia al variar cada parametro
print("\nSensibilidad (max |F(param) - F(base)| al variar un parametro):")
base = TransitParams(t0=0.0, per=8.0, rp=0.06, b=0.3, rings=True, r_in=1.3, r_out=2.2,
                     incl_ring=50.0, theta_ring=30.0, tau=0.7)
tt = np.linspace(-0.6, 0.6, 241)
f0 = transit_flux(tt, base)
variations = {
    "r_in": 1.8, "r_out": 2.6, "incl_ring": 75.0, "theta_ring": 80.0,
    "tau": 0.15, "rp": 0.075,
}
for key, val in variations.items():
    q = TransitParams(**{**base.to_dict(), key: val})
    d = np.max(np.abs(transit_flux(tt, q) - f0))
    flag = d > 1e-5
    ok &= flag
    print(f"[{'OK ' if flag else 'FAIL'}] {key:11s} {getattr(base, key)} -> {val}: {d:.2e}")

# 7) Simetria: theta -> theta + 180 identico; incl -> mismo valor
q = TransitParams(**{**base.to_dict(), "theta_ring": base.theta_ring + 180.0})
report("simetria theta+180 (max |dF|)", np.max(np.abs(transit_flux(tt, q) - f0)), 1e-9)

print("\nTODAS LAS PRUEBAS OK" if ok else "\nHAY PRUEBAS FALLIDAS")
raise SystemExit(0 if ok else 1)
