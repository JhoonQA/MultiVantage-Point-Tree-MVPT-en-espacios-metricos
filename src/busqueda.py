from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any

from . import config as cfg
from .mvpt import MVPT, NodoMVPT

EPS = cfg.EPS


@dataclass
class ResultadoBusqueda:
    resultados: list[tuple[int, float]]
    stats: dict = field(default_factory=dict)

    def ids(self, arbol: MVPT) -> list[str]:
        return [arbol.ids[i] for i, _ in self.resultados]

    def distancias(self) -> list[float]:
        return [d for _, d in self.resultados]


def _stats_iniciales() -> dict:
    return {
        "dist_calculos": 0, "nodos_visitados": 0, "hojas_visitadas": 0,
        "ramas_exploradas": 0, "ramas_podadas": 0, "vps_evaluados": 0,
        "hoja_puntos_revisados": 0, "hoja_puntos_descartados": 0,
        "hoja_distancias_directas": 0, "candidatos": 0,
    }


def consulta_rango(arbol: MVPT, q: Any, r: float, traza: list | None = None) -> ResultadoBusqueda:
    stats = _stats_iniciales()
    if r < 0 or arbol.raiz is None:
        return ResultadoBusqueda([], stats)
    antes = arbol.dist_llamadas
    res: list[tuple[int, float]] = []
    dist_q = arbol._dist_q
    eps = EPS
    trazar = traza is not None

    def visitar(nodo: NodoMVPT, nivel: int, path_q: tuple[float, ...]) -> None:
        stats["nodos_visitados"] += 1
        dq1 = dist_q(q, nodo.sv1)
        stats["vps_evaluados"] += 1
        ev = None
        if trazar:
            ev = {"evento": "nodo", "nodo": nodo.id, "prof": nodo.profundidad,
                  "hoja": nodo.es_hoja, "dq1": round(dq1, 4), "dq2": None}
        if dq1 <= r + eps:
            res.append((nodo.sv1, dq1))
            if trazar:
                ev["vp1_en_rango"] = True

        if nodo.es_hoja:
            stats["hojas_visitadas"] += 1
            dq2 = None
            if nodo.sv2 is not None:
                dq2 = dist_q(q, nodo.sv2)
                stats["vps_evaluados"] += 1
                if trazar:
                    ev["dq2"] = round(dq2, 4)
                if dq2 <= r + eps:
                    res.append((nodo.sv2, dq2))
                    if trazar:
                        ev["vp2_en_rango"] = True
            if trazar:
                traza.append(ev)
            for punto in nodo.puntos:
                stats["hoja_puntos_revisados"] += 1
                motivo = ""
                if abs(dq1 - punto.d1) > r + eps:
                    motivo = "D1"
                elif dq2 is not None and abs(dq2 - punto.d2) > r + eps:
                    motivo = "D2"
                else:
                    for j, d_path in enumerate(punto.path):
                        if abs(path_q[j] - d_path) > r + eps:
                            motivo = f"PATH[{j + 1}]"
                            break
                if motivo:
                    stats["hoja_puntos_descartados"] += 1
                    if trazar:
                        traza.append({"evento": "punto", "nodo": nodo.id, "id": arbol.ids[punto.idx],
                                      "d1": round(punto.d1, 4),
                                      "d2": round(punto.d2, 4) if punto.d2 is not None else None,
                                      "path": [round(x, 4) for x in punto.path],
                                      "descartado": True, "motivo": motivo})
                    continue
                d = dist_q(q, punto.idx)
                stats["hoja_distancias_directas"] += 1
                if d <= r + eps:
                    res.append((punto.idx, d))
                if trazar:
                    traza.append({"evento": "punto", "nodo": nodo.id, "id": arbol.ids[punto.idx],
                                  "d1": round(punto.d1, 4),
                                  "d2": round(punto.d2, 4) if punto.d2 is not None else None,
                                  "path": [round(x, 4) for x in punto.path],
                                  "descartado": False, "motivo": "", "d": round(d, 4),
                                  "dentro": bool(d <= r + eps)})
            return

        dq2 = dist_q(q, nodo.sv2)
        stats["vps_evaluados"] += 1
        if trazar:
            ev["dq2"] = round(dq2, 4)
        if dq2 <= r + eps:
            res.append((nodo.sv2, dq2))
            if trazar:
                ev["vp2_en_rango"] = True
        if trazar:
            traza.append(ev)

        nueva_path = path_q
        if nivel <= arbol.p:
            nueva_path = nueva_path + (dq1,)
        if nivel + 1 <= arbol.p:
            nueva_path = nueva_path + (dq2,)

        poda_s1_cerca = dq1 - r > nodo.m1 + eps
        poda_s1_lejos = dq1 + r < nodo.m1_lejos - eps
        for c, hijo in enumerate(nodo.hijos):
            if hijo is None:
                continue
            s1, s2 = c // 2, c % 2
            poda, motivo = (poda_s1_cerca if s1 == 0 else poda_s1_lejos), "Sv1"
            if not poda:
                if s2 == 0:
                    poda, motivo = dq2 - r > nodo.m2[s1] + eps, "Sv2"
                else:
                    poda, motivo = dq2 + r < nodo.m2_lejos[s1] - eps, "Sv2"
            if poda:
                stats["ramas_podadas"] += 1
            else:
                stats["ramas_exploradas"] += 1
            if trazar:
                traza.append({
                    "evento": "hijo", "nodo": nodo.id, "hijo": hijo.id, "slot": c,
                    "lado_s1": "cerca" if s1 == 0 else "lejos",
                    "lado_s2": "cerca" if s2 == 0 else "lejos",
                    "cota_s1": round((dq1 - nodo.m1) if s1 == 0 else (nodo.m1_lejos - dq1), 4),
                    "cota_s2": round((dq2 - nodo.m2[s1]) if s2 == 0 else (nodo.m2_lejos[s1] - dq2), 4),
                    "podado": bool(poda), "motivo": motivo if poda else ""})
            if not poda:
                visitar(hijo, nivel + 2, nueva_path)

    visitar(arbol.raiz, 1, ())
    stats["dist_calculos"] = arbol.dist_llamadas - antes
    stats["candidatos"] = len(res)
    res.sort(key=lambda t: (t[1], t[0]))
    return ResultadoBusqueda(res, stats)


def consulta_knn(arbol: MVPT, q: Any, k: int, traza: list | None = None) -> ResultadoBusqueda:
    stats = _stats_iniciales()
    if k <= 0 or arbol.n == 0 or arbol.raiz is None:
        return ResultadoBusqueda([], stats)
    k = min(int(k), arbol.n)
    antes = arbol.dist_llamadas
    dist_q = arbol._dist_q
    eps = EPS
    trazar = traza is not None
    heap: list[tuple[float, int, int, float]] = []

    def tau() -> float:
        return -heap[0][0] if len(heap) == k else float("inf")

    def ofrecer(idx: int, d: float) -> None:
        if len(heap) < k:
            heapq.heappush(heap, (-d, -idx, idx, d))
        elif (d, idx) < (-heap[0][0], -heap[0][1]):
            heapq.heapreplace(heap, (-d, -idx, idx, d))

    def visitar(nodo: NodoMVPT, nivel: int, path_q: tuple[float, ...]) -> None:
        stats["nodos_visitados"] += 1
        dq1 = dist_q(q, nodo.sv1)
        stats["vps_evaluados"] += 1
        ofrecer(nodo.sv1, dq1)
        ev = None
        if trazar:
            ev = {"evento": "nodo", "nodo": nodo.id, "prof": nodo.profundidad,
                  "hoja": nodo.es_hoja, "dq1": round(dq1, 4), "dq2": None, "tau": None}

        if nodo.es_hoja:
            stats["hojas_visitadas"] += 1
            dq2 = None
            if nodo.sv2 is not None:
                dq2 = dist_q(q, nodo.sv2)
                stats["vps_evaluados"] += 1
                ofrecer(nodo.sv2, dq2)
                if trazar:
                    ev["dq2"] = round(dq2, 4)
            if trazar:
                ev["tau"] = round(tau(), 4)
                traza.append(ev)
            for punto in nodo.puntos:
                stats["hoja_puntos_revisados"] += 1
                cota = abs(dq1 - punto.d1)
                if dq2 is not None:
                    cota = max(cota, abs(dq2 - punto.d2))
                for j, d_path in enumerate(punto.path):
                    cota = max(cota, abs(path_q[j] - d_path))
                descartado = cota > tau() + eps
                if descartado:
                    stats["hoja_puntos_descartados"] += 1
                    if trazar:
                        traza.append({"evento": "punto", "nodo": nodo.id, "id": arbol.ids[punto.idx],
                                      "cota": round(cota, 4), "tau": round(tau(), 4), "descartado": True})
                    continue
                d = dist_q(q, punto.idx)
                stats["hoja_distancias_directas"] += 1
                ofrecer(punto.idx, d)
                if trazar:
                    traza.append({"evento": "punto", "nodo": nodo.id, "id": arbol.ids[punto.idx],
                                  "cota": round(cota, 4), "tau": round(tau(), 4),
                                  "descartado": False, "d": round(d, 4)})
            return

        dq2 = dist_q(q, nodo.sv2)
        stats["vps_evaluados"] += 1
        ofrecer(nodo.sv2, dq2)
        if trazar:
            ev["dq2"] = round(dq2, 4)
            ev["tau"] = round(tau(), 4)
            traza.append(ev)

        nueva_path = path_q
        if nivel <= arbol.p:
            nueva_path = nueva_path + (dq1,)
        if nivel + 1 <= arbol.p:
            nueva_path = nueva_path + (dq2,)

        hijos: list[tuple[float, int, NodoMVPT]] = []
        t_actual = tau()
        for c, hijo in enumerate(nodo.hijos):
            if hijo is None:
                continue
            s1, s2 = c // 2, c % 2
            cota1 = (dq1 - nodo.m1) if s1 == 0 else (nodo.m1_lejos - dq1)
            cota2 = (dq2 - nodo.m2[s1]) if s2 == 0 else (nodo.m2_lejos[s1] - dq2)
            cota = max(0.0, cota1, cota2)
            if cota > t_actual + eps:
                stats["ramas_podadas"] += 1
                if trazar:
                    traza.append({"evento": "hijo", "nodo": nodo.id, "hijo": hijo.id, "slot": c,
                                  "cota": round(cota, 4), "tau": round(t_actual, 4), "podado": True})
                continue
            hijos.append((cota, c, hijo))
        hijos.sort(key=lambda x: (x[0], x[1]))
        for cota, c, hijo in hijos:
            t_actual = tau()
            if cota > t_actual + eps:
                stats["ramas_podadas"] += 1
                if trazar:
                    traza.append({"evento": "hijo", "nodo": nodo.id, "hijo": hijo.id, "slot": c,
                                  "cota": round(cota, 4), "tau": round(t_actual, 4), "podado": True})
                continue
            stats["ramas_exploradas"] += 1
            if trazar:
                traza.append({"evento": "hijo", "nodo": nodo.id, "hijo": hijo.id, "slot": c,
                              "cota": round(cota, 4), "tau": round(t_actual, 4), "podado": False})
            visitar(hijo, nivel + 2, nueva_path)

    visitar(arbol.raiz, 1, ())
    stats["dist_calculos"] = arbol.dist_llamadas - antes
    resultados = sorted([(idx, d) for _, _, idx, d in heap], key=lambda t: (t[1], t[0]))
    stats["candidatos"] = len(resultados)
    return ResultadoBusqueda(resultados, stats)


def fuerza_bruta_rango(arbol: MVPT, q: Any, r: float) -> ResultadoBusqueda:
    res: list[tuple[int, float]] = []
    if r < 0:
        return ResultadoBusqueda([], {"dist_calculos": 0, "candidatos": 0})
    dist = arbol.dist
    for i, item in enumerate(arbol.items):
        d = dist(q, item)
        if d <= r + EPS:
            res.append((i, d))
    res.sort(key=lambda t: (t[1], t[0]))
    return ResultadoBusqueda(res, {"dist_calculos": arbol.n, "candidatos": len(res)})


def fuerza_bruta_knn(arbol: MVPT, q: Any, k: int) -> ResultadoBusqueda:
    if k <= 0 or arbol.n == 0:
        return ResultadoBusqueda([], {"dist_calculos": 0, "candidatos": 0})
    k = min(int(k), arbol.n)
    dist = arbol.dist
    pares = [(i, dist(q, item)) for i, item in enumerate(arbol.items)]
    pares.sort(key=lambda t: (t[1], t[0]))
    return ResultadoBusqueda(pares[:k], {"dist_calculos": arbol.n, "candidatos": len(pares)})


def resultados_iguales(a: ResultadoBusqueda, b: ResultadoBusqueda, tol: float = 1e-9) -> bool:
    if len(a.resultados) != len(b.resultados):
        return False
    for (ia, da), (ib, db) in zip(a.resultados, b.resultados):
        if ia != ib or abs(da - db) > tol:
            return False
    return True
