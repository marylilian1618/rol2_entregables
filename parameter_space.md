| Parámetro | Símbolo | Unidad | Mín | Máx | Muestreo | Justificación |
|---|---|---|---|---|---|---|
| `rp` | Rp/R* | - | 0.03 | 0.12 | uniforme | Sub-Saturnos a Jupiteres calientes/templados; por debajo de ~0.03 el anillo queda enterrado en el ruido de TESS. |
| `b` | b | - | 0.0 | 0.8 | uniforme | Evita transitos rasantes, donde la degeneracion con el limb darkening domina. |
| `per` | P | d | 5.0 | 25.0 | log-uniforme | Garantiza >=1-4 transitos por sector (27 d); P largos = anillos mas estables (Hill grande) pero menos transitos. |
| `rho_star` | rho* | rho_sun | 0.5 | 2.0 | uniforme | Estrellas FGK de la secuencia principal en TESS; fija a/R*. |
| `r_in` | r_in/Rp | Rp | 1.2 | 2.0 | uniforme | Borde interno tipo Saturno (D/C ring ~1.1-1.2) hasta huecos amplios. |
| `r_out` | r_out/Rp | Rp | 1.5 | 2.6 | uniforme | Limite de Roche ~2.46 Rp para rho_anillo = rho_planeta (Saturno A-ring: 2.27). Se impone r_out > r_in + 0.2. |
| `incl_ring` | i_ring | deg | 0.0 | 80.0 | uniforme en cos(i) | Inclinacion aparente (0 = de frente). >80 deg = casi de canto, casi degenerado con un planeta mayor; se muestrea uniforme en cos(i) (orientaciones isotropicas del polo del anillo). |
| `theta_ring` | theta | deg | 0.0 | 180.0 | uniforme | Angulo de posicion del eje mayor proyectado respecto del movimiento orbital; periodico en 180 deg. |
| `tau` | tau_n | - | 0.1 | 3.0 | log-uniforme | Profundidad optica normal: anillos Saturno ~0.1-3; <0.1 es casi invisible. |

Cortes adicionales: `r_out > r_in + 0.2`; `r_out ≤ 2.6 Rp` (Roche); `r_out ≤ 0.5 R_Hill` (planeta de 1 M_Jup, estrella de 1 M_sun).
Valores fijos: u1 = 0.40, u2 = 0.25 (TESS, tipo G); órbita circular.
