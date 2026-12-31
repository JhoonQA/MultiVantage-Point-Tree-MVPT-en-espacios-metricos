from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "datos"
RES_DIR = ROOT / "resultados"
FIG_DIR = RES_DIR / "figuras"
for _d in (DATA_DIR, RES_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
EPS = 1e-12

MVPT_K = 8
MVPT_P = 2
TOY_K = 2
TOY_P = 2

N_CONSULTAS_RANGO = {"toy": 1, "digitos": 60, "sintetico": 100, "cadenas": 40}
N_CONSULTAS_KNN = {"toy": 1, "digitos": 60, "sintetico": 100, "cadenas": 40}
CUANTILES_RADIO = [0.01, 0.05, 0.10, 0.20]
RADIOS_CADENAS = [1, 2, 3, 4]
KS_KNN = [1, 5, 10, 20]
REPETICIONES_TIEMPO = 5

DIGITOS_N_INDICE = 1600
DIGITOS_SEMILLA_MEZCLA = 42

SINT_N_INDICE = 1900
SINT_N_CONSULTA = 100
SINT_D = 2
SINT_CLUSTERS = 9
SINT_SIGMA = 0.55
SINT_SEP = 4.2

DIM_N_INDICE = 1200
DIM_N_CONSULTA = 40
DIMENSIONES = [2, 4, 8, 16, 32, 64, 128]

ESC_N_INDICE = [250, 500, 1000, 2000, 4000, 8000]
ESC_N_CONSULTA = 30
ESC_D = 4

CAD_N_INDICE = 400
CAD_N_CONSULTA = 40
CAD_LONGITUD_MIN = 4
CAD_LONGITUD_MAX = 12

SENS_K = [2, 3, 4, 24, 98, 398]
SENS_P = [0, 2, 4, 6, 8]
SENS_N_CONSULTAS = 40
SENS_KNN_K = 10

DIM_KNN_K = 5
DIM_CUANTIL_RANGO = 0.05
ESC_KNN_K = 5
ESC_CUANTIL_RANGO = 0.05

TOY_PUNTOS = [
    ("P01", 1.2, 3.4), ("P02", 4.8, 1.6), ("P03", 8.1, 2.9),
    ("P04", 6.3, 6.7), ("P05", 2.5, 7.8), ("P06", 9.4, 7.2),
    ("P07", 5.1, 4.3), ("P08", 11.0, 4.6), ("P09", 0.7, 9.1),
    ("P10", 7.6, 9.4), ("P11", 3.3, 2.2), ("P12", 10.2, 9.8),
    ("P13", 4.4, 8.6), ("P14", 8.8, 5.4), ("P15", 2.0, 5.1),
]
TOY_Q = (5.6, 5.8)
TOY_RADIO = 3.0
TOY_KNN_K = 4

AZUL = "#1F3864"
AZUL_MED = "#2E75B6"
AZUL_CLARO = "#D9E2F3"
TEAL = "#1F7A7A"
NARANJA = "#C55A11"
ROJO = "#B91C1C"
VERDE = "#3F7D3A"
GRIS = "#6B7280"
GRIS_CLARO = "#E5E7EB"
FONDO = "#FFFFFF"
NEGRO = "#111827"
PALETA = [AZUL, TEAL, NARANJA, ROJO, VERDE, AZUL_MED, GRIS]
COLORES_GRUPO = ["#2E75B6", "#D97706", "#1F7A7A", "#B91C1C"]
