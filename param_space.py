"""Espacio de parametros fisicos (Rol 2).  Genera parameter_space.csv / .md"""
import csv
import numpy as np
from scipy.stats import qmc

from ringtransit import TransitParams, physical_checks

# nombre, simbolo, unidad, min, max, muestreo, justificacion
PARAMS = [
    ("rp", "Rp/R*", "-", 0.03, 0.12, "uniforme",
     "Sub-Saturnos a Jupiteres calientes/templados; por debajo de ~0.03 el anillo "
     "queda enterrado en el ruido de TESS."),
    ("b", "b", "-", 0.0, 0.8, "uniforme",
     "Evita transitos rasantes, donde la degeneracion con el limb darkening domina."),
    ("per", "P", "d", 5.0, 25.0, "log-uniforme",
     "Garantiza >=1-4 transitos por sector (27 d); P largos = anillos mas "
     "estables (Hill grande) pero menos transitos."),
    ("rho_star", "rho*", "rho_sun", 0.5, 2.0, "uniforme",
     "Estrellas FGK de la secuencia principal en TESS; fija a/R*."),
    ("r_in", "r_in/Rp", "Rp", 1.2, 2.0, "uniforme",
     "Borde interno tipo Saturno (D/C ring ~1.1-1.2) hasta huecos amplios."),
    ("r_out", "r_out/Rp", "Rp", 1.5, 2.6, "uniforme",
     "Limite de Roche ~2.46 Rp para rho_anillo = rho_planeta (Saturno A-ring: 2.27). "
     "Se impone r_out > r_in + 0.2."),
    ("incl_ring", "i_ring", "deg", 0.0, 80.0, "uniforme en cos(i)",
     "Inclinacion aparente (0 = de frente). >80 deg = casi de canto, "
     "casi degenerado con un planeta mayor; se muestrea uniforme en cos(i) "
     "(orientaciones isotropicas del polo del anillo)."),
    ("theta_ring", "theta", "deg", 0.0, 180.0, "uniforme",
     "Angulo de posicion del eje mayor proyectado respecto del movimiento orbital; "
     "periodico en 180 deg."),
    ("tau", "tau_n", "-", 0.1, 3.0, "log-uniforme",
     "Profundidad optica normal: anillos Saturno ~0.1-3; <0.1 es casi invisible."),
]


def sample(n, seed=0):
    """Muestreo Sobol/LHS del espacio; devuelve lista de dicts con parametros.

    Aplica los cortes fisicos: r_out > r_in + 0.2, r_out <= limite de Roche (2.6),
    estabilidad de Hill (r_out <= 0.5 R_Hill).
    """
    d = len(PARAMS)
    sob = qmc.Sobol(d=d, scramble=True, seed=seed)
    out = []
    while len(out) < n:
        u = sob.random(max(n, 64))
        for row in u:
            v = {}
            for (name, _, _, lo, hi, kind, _), x in zip(PARAMS, row):
                if kind.startswith("log"):
                    v[name] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
                elif kind == "uniforme en cos(i)":
                    c = np.cos(np.radians(hi)) + x * (1.0 - np.cos(np.radians(hi)))
                    v[name] = float(np.degrees(np.arccos(c)))
                else:
                    v[name] = float(lo + x * (hi - lo))
            if v["r_out"] < v["r_in"] + 0.2:
                continue
            p = TransitParams(rings=True, **v)
            chk = physical_checks(p)
            if not (chk["stable_hill"] and chk["inside_roche"]):
                continue
            out.append(v)
            if len(out) == n:
                break
    return out


def write_tables(path_csv="parameter_space.csv", path_md="parameter_space.md"):
    with open(path_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["parametro", "simbolo", "unidad", "min", "max", "muestreo", "justificacion"])
        w.writerows(PARAMS)
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("| Parámetro | Símbolo | Unidad | Mín | Máx | Muestreo | Justificación |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in PARAMS:
            f.write("| `{}` | {} | {} | {} | {} | {} | {} |\n".format(*r))
        f.write("\nCortes adicionales: `r_out > r_in + 0.2`; `r_out ≤ 2.6 Rp` (Roche); "
                "`r_out ≤ 0.5 R_Hill` (planeta de 1 M_Jup, estrella de 1 M_sun).\n"
                "Valores fijos: u1 = 0.40, u2 = 0.25 (TESS, tipo G); órbita circular.\n")


if __name__ == "__main__":
    write_tables()
    print("parameter_space.csv / .md escritos")
