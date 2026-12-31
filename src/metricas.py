from __future__ import annotations

import itertools
import math
from typing import Callable, Sequence

import numpy as np

from . import config as cfg

Distancia = Callable[[object, object], float]


def euclidiana(a: Sequence[float], b: Sequence[float]) -> float:
    return float(math.dist(a, b))


def manhattan(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(abs(x - y) for x, y in zip(a, b)))


def chebyshev(a: Sequence[float], b: Sequence[float]) -> float:
    return float(max(abs(x - y) for x, y in zip(a, b)))


def levenshtein(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    previa = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        actual = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            actual[j] = min(
                previa[j] + 1,
                actual[j - 1] + 1,
                previa[j - 1] + (ca != cb),
            )
        previa = actual
    return float(previa[-1])


def verificar_axiomas(dist: Distancia, elementos: Sequence[object], max_triples: int | None = None,
                      semilla: int = cfg.SEED, tol: float = 1e-9) -> dict:
    rng = np.random.default_rng(semilla)
    n = len(elementos)
    exhaustivo = n <= 25
    if exhaustivo:
        pares = list(itertools.combinations(range(n), 2))
        ternas = list(itertools.permutations(range(n), 3)) if max_triples is None else None
        if ternas is None:
            ternas = [tuple(rng.integers(0, n, size=3)) for _ in range(max_triples)]
    else:
        n_pares = min(n * (n - 1) // 2, 4000)
        pares = [tuple(sorted(rng.choice(n, size=2, replace=False))) for _ in range(n_pares)]
        pares = list(dict.fromkeys(pares))
        ternas = [tuple(rng.integers(0, n, size=3)) for _ in range(max_triples or 20000)]

    idx_id = range(n) if n <= 400 else rng.choice(n, size=400, replace=False)
    no_negatividad = True
    identidad = True
    for i in idx_id:
        d_ii = float(dist(elementos[i], elementos[i]))
        if d_ii < -tol:
            no_negatividad = False
        if abs(d_ii) > tol:
            identidad = False

    simetria = True
    max_asimetria = 0.0
    for i, j in pares:
        dij = float(dist(elementos[i], elementos[j]))
        dji = float(dist(elementos[j], elementos[i]))
        if dij < -tol:
            no_negatividad = False
        max_asimetria = max(max_asimetria, abs(dij - dji))
        if abs(dij - dji) > tol:
            simetria = False
        if i != j and dij <= tol:
            identidad = False

    max_exceso = -math.inf
    for i, j, k in ternas:
        d_ij = float(dist(elementos[i], elementos[j]))
        d_jk = float(dist(elementos[j], elementos[k]))
        d_ik = float(dist(elementos[i], elementos[k]))
        exceso = d_ik - d_ij - d_jk
        if exceso > max_exceso:
            max_exceso = exceso
    if max_exceso == -math.inf:
        max_exceso = 0.0
    desigualdad = max_exceso <= tol
    return {
        "n": int(n),
        "exhaustivo": bool(exhaustivo),
        "n_pares_evaluados": int(len(pares)),
        "n_ternas_evaluadas": int(len(ternas)),
        "no_negatividad": bool(no_negatividad),
        "identidad": bool(identidad),
        "simetria": bool(simetria),
        "desigualdad_triangular": bool(desigualdad),
        "max_asimetria": float(max_asimetria),
        "max_exceso": float(max_exceso),
        "tol": float(tol),
        "cumple": bool(no_negatividad and identidad and simetria and desigualdad),
    }


def matriz_distancias(elementos: Sequence[object], dist: Distancia) -> np.ndarray:
    n = len(elementos)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = float(dist(elementos[i], elementos[j]))
    return D
