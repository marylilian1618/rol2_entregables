# Rol 2 — Modelado físico e inyección de anillos
Proyecto: *Empirically calibrated detection limits for exoplanetary rings in TESS photometry*

## Entregables
| Entregable | Archivo |
|---|---|
| Generador reproducible de tránsitos con anillos | `ringtransit.py` (+ `test_model.py`, `inject.py`) |
| Tabla del espacio de parámetros | `parameter_space.csv` / `.md` (`param_space.py` genera y muestrea) |
| Banco piloto de señales inyectadas | `pilot_bank/signal_XXX.npz` + `pilot_catalog.csv` (`make_pilot.py`, semilla 2026) |
| Figuras sin anillos / con anillos / residuo | `figures/fig1…fig4` (`make_figures.py`) |

## Reproducir
    pip install numpy scipy matplotlib pandas batman-package   # batman solo para validar
    python test_model.py && python param_space.py && python make_pilot.py && python make_figures.py
    python make_pilot.py --lc-dir RUTA/curvas_procesadas       # con curvas TESS reales

## Convenciones
Estrella R*=1, limb darkening cuadrático. Anillo = elipse centrada en el planeta: `incl_ring` (0°=de frente, 90°=de canto; b/a=cos i), `theta_ring` (ángulo del eje mayor respecto al movimiento orbital), `tau` (profundidad óptica normal; opacidad proyectada α=1−exp(−τ/cos i)).

## Limitaciones
- **Las curvas base del banco piloto son sintéticas** (ruido blanco + rojo, 2 min): en el entorno de trabajo no hay acceso a MAST. `make_pilot.py --lc-dir` las reemplaza por curvas reales procesadas del Rol 1.
- Sin grosor vertical del anillo, dispersión hacia adelante, sombras, excentricidad ni huecos/estructura interna.
- El residuo se define frente al mejor ajuste sin anillos (Rp, b, t0, ρ* libres; P y LD fijos), sin ruido.
