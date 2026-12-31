from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def a_python(obj: Any):
    if isinstance(obj, dict):
        return {str(k): a_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [a_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def guardar_json(path, obj) -> None:
    Path(path).write_text(json.dumps(a_python(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def cargar_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def guardar_csv(path, df: pd.DataFrame) -> None:
    df.to_csv(path, index=False, encoding="utf-8")


def medir_tiempo(funcion, repeticiones: int = 1):
    tiempos = []
    resultado = None
    for _ in range(max(1, repeticiones)):
        t0 = time.perf_counter()
        resultado = funcion()
        tiempos.append(time.perf_counter() - t0)
    tiempos.sort()
    return resultado, tiempos[len(tiempos) // 2]


def fmt_pct(x: float, dec: int = 1) -> str:
    return f"{100.0 * x:.{dec}f} %"


def fmt_miles(x: float, dec: int = 0) -> str:
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")
