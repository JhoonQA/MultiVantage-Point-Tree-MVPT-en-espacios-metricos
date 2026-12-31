from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from . import config as cfg

Distancia = Callable[[Any, Any], float]


@dataclass
class PuntoHoja:
    idx: int
    path: tuple[float, ...] = ()
    d1: float = 0.0
    d2: float | None = None


class NodoMVPT:

    __slots__ = ("id", "profundidad", "nivel", "es_hoja", "sv1", "sv2", "m1", "m1_lejos",
                 "m2", "m2_lejos", "hijos", "puntos", "tamano", "padre", "slot")

    def __init__(self, nodo_id: int, profundidad: int, nivel: int, es_hoja: bool,
                 tamano: int, padre: int | None = None, slot: int = -1):
        self.id = nodo_id
        self.profundidad = profundidad
        self.nivel = nivel
        self.es_hoja = es_hoja
        self.sv1: int | None = None
        self.sv2: int | None = None
        self.m1: float | None = None
        self.m1_lejos: float | None = None
        self.m2: tuple[float, float] | None = None
        self.m2_lejos: tuple[float, float] | None = None
        self.hijos: list[NodoMVPT | None] = [None, None, None, None]
        self.puntos: list[PuntoHoja] = []
        self.tamano = tamano
        self.padre = padre
        self.slot = slot


class MVPT:

    def __init__(self, X: Sequence[Any] | np.ndarray, dist: Distancia, k: int = cfg.MVPT_K,
                 p: int = cfg.MVPT_P, ids: Sequence[str] | None = None,
                 registrar_traza: bool = False):
        if k < 1:
            raise ValueError("k debe ser >= 1")
        if p < 0:
            raise ValueError("p debe ser >= 0")
        self.X_original = X
        self.items = self._preparar_items(X)
        self.n = len(self.items)
        self.dist = dist
        self.k = int(k)
        self.p = int(p)
        self.ids = [str(v) for v in ids] if ids is not None else [f"x{i:04d}" for i in range(self.n)]
        if len(self.ids) != self.n:
            raise ValueError("ids y X deben tener la misma longitud")
        self.id_a_idx = {v: i for i, v in enumerate(self.ids)}
        self.dist_llamadas = 0
        self.dist_construccion = 0
        self.traza: list[dict] = []
        self.registrar_traza = bool(registrar_traza)
        self.nodos: list[NodoMVPT] = []
        self._siguiente_id = 0

        t0 = time.perf_counter()
        self.raiz = self._construir(list(range(self.n)), {i: () for i in range(self.n)},
                                    nivel=1, profundidad=0, padre=None, slot=-1)
        self.tiempo_construccion = time.perf_counter() - t0
        self.dist_construccion = self.dist_llamadas

    @staticmethod
    def _preparar_items(X) -> list[Any]:
        if isinstance(X, np.ndarray):
            if X.ndim == 2:
                return [tuple(map(float, fila)) for fila in X]
            return list(X)
        if isinstance(X, (list, tuple)):
            if len(X) == 0:
                return []
            if isinstance(X[0], (list, tuple, np.ndarray)) and not isinstance(X[0], (str, bytes)):
                return [tuple(map(float, fila)) for fila in X]
            return list(X)
        return list(X)

    def _dist_idx(self, i: int, j: int) -> float:
        self.dist_llamadas += 1
        return float(self.dist(self.items[i], self.items[j]))

    def _dist_q(self, q: Any, j: int) -> float:
        self.dist_llamadas += 1
        return float(self.dist(q, self.items[j]))

    def _nuevo_nodo(self, profundidad: int, nivel: int, es_hoja: bool, tamano: int,
                    padre: int | None, slot: int) -> NodoMVPT:
        nodo = NodoMVPT(self._siguiente_id, profundidad, nivel, es_hoja, tamano, padre, slot)
        self._siguiente_id += 1
        self.nodos.append(nodo)
        return nodo

    def _construir(self, idxs: list[int], paths: dict[int, tuple[float, ...]], nivel: int,
                   profundidad: int, padre: int | None, slot: int) -> NodoMVPT | None:
        s = len(idxs)
        if s == 0:
            return None
        if s <= self.k + 2:
            return self._crear_hoja(idxs, paths, nivel, profundidad, padre, slot)

        sv1 = idxs[0]
        resto = idxs[1:]
        d1 = {i: self._dist_idx(sv1, i) for i in resto}
        if nivel <= self.p:
            for i in resto:
                paths[i] = paths[i] + (d1[i],)

        orden = sorted(resto, key=lambda i: (d1[i], self.ids[i]))
        mitad = len(orden) // 2
        if mitad == 0:
            return self._crear_hoja(idxs, paths, nivel, profundidad, padre, slot)
        ss1 = orden[:mitad]
        ss2 = orden[mitad:]
        m1 = d1[ss1[-1]]
        m1_lejos = d1[ss2[0]]

        sv2 = sorted(ss2, key=lambda i: (-d1[i], self.ids[i]))[0]
        ss2_sin = [i for i in ss2 if i != sv2]

        d2 = {i: self._dist_idx(sv2, i) for i in (*ss1, *ss2_sin)}
        if nivel + 1 <= self.p:
            for i in d2:
                paths[i] = paths[i] + (d2[i],)

        orden1 = sorted(ss1, key=lambda i: (d2[i], self.ids[i]))
        h1 = len(orden1) // 2
        c00, c01 = orden1[:h1], orden1[h1:]
        m2_1 = d2[c00[-1]] if c00 else 0.0
        m2_1_lejos = d2[c01[0]] if c01 else m2_1

        orden2 = sorted(ss2_sin, key=lambda i: (d2[i], self.ids[i]))
        h2 = len(orden2) // 2
        c10, c11 = orden2[:h2], orden2[h2:]
        m2_2 = d2[c10[-1]] if c10 else 0.0
        m2_2_lejos = d2[c11[0]] if c11 else m2_2

        nodo = self._nuevo_nodo(profundidad, nivel, False, s, padre, slot)
        nodo.sv1, nodo.sv2 = sv1, sv2
        nodo.m1, nodo.m1_lejos = float(m1), float(m1_lejos)
        nodo.m2 = (float(m2_1), float(m2_2))
        nodo.m2_lejos = (float(m2_1_lejos), float(m2_2_lejos))

        hijos_idx = [c00, c01, c10, c11]
        for c, sub in enumerate(hijos_idx):
            if sub:
                nodo.hijos[c] = self._construir(list(sub), dict(paths), nivel + 2,
                                                profundidad + 1, nodo.id, c)

        if self.registrar_traza:
            self.traza.append({
                "tipo": "interno", "nodo": nodo.id, "profundidad": profundidad, "nivel": nivel,
                "tamano": s, "ids_entrada": [self.ids[i] for i in idxs],
                "sv1": self.ids[sv1],
                "d1": {self.ids[i]: float(v) for i, v in d1.items()},
                "m1": float(m1), "m1_lejos": float(m1_lejos),
                "ss1": [self.ids[i] for i in ss1], "ss2": [self.ids[i] for i in ss2],
                "sv2": self.ids[sv2],
                "d2": {self.ids[i]: float(v) for i, v in d2.items()},
                "m2": [float(m2_1), float(m2_2)],
                "m2_lejos": [float(m2_1_lejos), float(m2_2_lejos)],
                "hijos": [[self.ids[i] for i in sub] for sub in hijos_idx],
                "hijos_nodo": [h.id if h is not None else None for h in nodo.hijos],
            })
        return nodo

    def _crear_hoja(self, idxs: list[int], paths: dict[int, tuple[float, ...]], nivel: int,
                    profundidad: int, padre: int | None, slot: int) -> NodoMVPT:
        sv1 = idxs[0]
        resto = idxs[1:]
        nodo = self._nuevo_nodo(profundidad, nivel, True, len(idxs), padre, slot)
        nodo.sv1 = sv1
        if not resto:
            return nodo

        d1 = {i: self._dist_idx(sv1, i) for i in resto}
        sv2 = sorted(resto, key=lambda i: (-d1[i], self.ids[i]))[0]
        nodo.sv2 = sv2
        resto2 = [i for i in resto if i != sv2]
        d2 = {i: self._dist_idx(sv2, i) for i in resto2}
        nodo.puntos = [PuntoHoja(idx=i, path=paths[i], d1=d1[i], d2=d2[i]) for i in resto2]

        if self.registrar_traza:
            self.traza.append({
                "tipo": "hoja", "nodo": nodo.id, "profundidad": profundidad, "nivel": nivel,
                "tamano": len(idxs), "ids_entrada": [self.ids[i] for i in idxs],
                "sv1": self.ids[sv1], "sv2": self.ids[sv2] if nodo.sv2 is not None else None,
                "d1": {self.ids[i]: float(v) for i, v in d1.items()},
                "d2": {self.ids[i]: float(v) for i, v in d2.items()},
                "puntos": [{
                    "id": self.ids[p.idx], "d1": float(p.d1),
                    "d2": float(p.d2) if p.d2 is not None else None,
                    "path": [float(x) for x in p.path],
                } for p in nodo.puntos],
            })
        return nodo

    def propiedades(self) -> dict:
        internos = [nd for nd in self.nodos if not nd.es_hoja]
        hojas = [nd for nd in self.nodos if nd.es_hoja]
        regulares = sum(len(nd.puntos) for nd in hojas)
        vps_hoja = sum(1 + (1 if nd.sv2 is not None else 0) for nd in hojas)
        dist_hoja = sum(len(p.path) + 1 + (1 if p.d2 is not None else 0) for nd in hojas for p in nd.puntos)
        tamanos_hoja = [len(nd.puntos) for nd in hojas] or [0]
        return {
            "n": self.n, "k": self.k, "p": self.p,
            "nodos_totales": len(self.nodos), "nodos_internos": len(internos), "hojas": len(hojas),
            "altura": (max(nd.profundidad for nd in self.nodos) + 1) if self.nodos else 0,
            "vps_internos": 2 * len(internos), "vps_hoja": vps_hoja,
            "puntos_regulares_hoja": regulares,
            "puntos_almacenados": 2 * len(internos) + vps_hoja + regulares,
            "max_puntos_regulares_hoja": max(tamanos_hoja),
            "min_puntos_regulares_hoja": min(tamanos_hoja),
            "media_puntos_regulares_hoja": (regulares / len(hojas)) if hojas else 0.0,
            "distancias_precomputadas_hoja": int(dist_hoja),
            "flotantes_umbral": 6 * len(internos),
            "dist_construccion": int(self.dist_construccion),
            "tiempo_construccion_s": float(self.tiempo_construccion),
            "hojas_vacias_regulares": int(sum(1 for t in tamanos_hoja if t == 0)),
        }

    def exportar_dict(self) -> dict:
        def nodo_a_dict(nd: NodoMVPT | None) -> dict | None:
            if nd is None:
                return None
            base = {"id": nd.id, "profundidad": nd.profundidad, "nivel": nd.nivel,
                    "es_hoja": nd.es_hoja, "tamano": nd.tamano}
            if nd.es_hoja:
                base.update({
                    "sv1": self.ids[nd.sv1], "sv2": self.ids[nd.sv2] if nd.sv2 is not None else None,
                    "puntos": [{"id": self.ids[p.idx], "d1": float(p.d1),
                                "d2": float(p.d2) if p.d2 is not None else None,
                                "path": [float(x) for x in p.path]} for p in nd.puntos],
                })
            else:
                base.update({
                    "sv1": self.ids[nd.sv1], "sv2": self.ids[nd.sv2],
                    "m1": float(nd.m1), "m1_lejos": float(nd.m1_lejos),
                    "m2": [float(x) for x in nd.m2], "m2_lejos": [float(x) for x in nd.m2_lejos],
                    "hijos": [nodo_a_dict(h) for h in nd.hijos],
                })
            return base
        return {"propiedades": self.propiedades(), "raiz": nodo_a_dict(self.raiz), "traza": self.traza}

    def recolectar_idx(self, nodo: NodoMVPT | None) -> list[int]:
        if nodo is None:
            return []
        out: list[int] = []
        if nodo.es_hoja:
            out.append(nodo.sv1)
            if nodo.sv2 is not None:
                out.append(nodo.sv2)
            out.extend(p.idx for p in nodo.puntos)
            return out
        out.extend([nodo.sv1, nodo.sv2])
        for h in nodo.hijos:
            out.extend(self.recolectar_idx(h))
        return out

    def validar_estructura(self, verificar_intervalos: bool = True) -> list[str]:
        errores: list[str] = []
        vistos: list[int] = []

        def rec(nd: NodoMVPT | None):
            if nd is None:
                return
            if not nd.es_hoja:
                if nd.sv1 == nd.sv2:
                    errores.append(f"nodo {nd.id}: Sv1 == Sv2")
                vistos.extend([nd.sv1, nd.sv2])
                if nd.m1 is None or nd.m1_lejos is None or nd.m2 is None or nd.m2_lejos is None:
                    errores.append(f"nodo {nd.id}: faltan umbrales")
                elif nd.m1 > nd.m1_lejos + 1e-12:
                    errores.append(f"nodo {nd.id}: m1 > m1_lejos")
                for s in (0, 1):
                    if nd.m2[s] > nd.m2_lejos[s] + 1e-12:
                        errores.append(f"nodo {nd.id}: m2[{s}] > m2_lejos[{s}]")
                total_hijos = 0
                for c, h in enumerate(nd.hijos):
                    if h is None:
                        continue
                    total_hijos += h.tamano
                    if h.padre != nd.id or h.slot != c:
                        errores.append(f"nodo {nd.id}: enlace padre/slot inconsistente en hijo {c}")
                    if verificar_intervalos:
                        s1, s2 = c // 2, c % 2
                        for i in self.recolectar_idx(h):
                            d_sv1 = float(self.dist(self.items[i], self.items[nd.sv1]))
                            d_sv2 = float(self.dist(self.items[i], self.items[nd.sv2]))
                            if s1 == 0 and d_sv1 > nd.m1 + 1e-9:
                                errores.append(f"nodo {nd.id} hijo {c}: punto {i} viola lado cercano de Sv1")
                            if s1 == 1 and d_sv1 < nd.m1_lejos - 1e-9:
                                errores.append(f"nodo {nd.id} hijo {c}: punto {i} viola lado lejano de Sv1")
                            if s2 == 0 and d_sv2 > nd.m2[s1] + 1e-9:
                                errores.append(f"nodo {nd.id} hijo {c}: punto {i} viola lado cercano de Sv2")
                            if s2 == 1 and d_sv2 < nd.m2_lejos[s1] - 1e-9:
                                errores.append(f"nodo {nd.id} hijo {c}: punto {i} viola lado lejano de Sv2")
                    rec(h)
                if 2 + total_hijos != nd.tamano:
                    errores.append(f"nodo {nd.id}: tamaño {nd.tamano} != 2 + hijos ({2 + total_hijos})")
            else:
                if nd.tamano > self.k + 2:
                    errores.append(f"hoja {nd.id}: tamaño {nd.tamano} > k+2")
                if nd.sv1 is None:
                    errores.append(f"hoja {nd.id}: sin Sv1")
                vistos.append(nd.sv1)
                if nd.sv2 is not None:
                    if nd.sv2 == nd.sv1:
                        errores.append(f"hoja {nd.id}: Sv1 == Sv2")
                    vistos.append(nd.sv2)
                if nd.sv2 is None and nd.puntos:
                    errores.append(f"hoja {nd.id}: puntos regulares sin Sv2")
                for p in nd.puntos:
                    if p.d2 is None:
                        errores.append(f"hoja {nd.id}: punto {p.idx} sin D2")
                    if len(p.path) > self.p:
                        errores.append(f"hoja {nd.id}: PATH de {p.idx} excede p")
                    vistos.append(p.idx)
                if verificar_intervalos:
                    for p in nd.puntos:
                        if abs(float(self.dist(self.items[p.idx], self.items[nd.sv1])) - p.d1) > 1e-9:
                            errores.append(f"hoja {nd.id}: D1 inconsistente para {p.idx}")
                        if nd.sv2 is not None and p.d2 is not None:
                            if abs(float(self.dist(self.items[p.idx], self.items[nd.sv2])) - p.d2) > 1e-9:
                                errores.append(f"hoja {nd.id}: D2 inconsistente para {p.idx}")

        rec(self.raiz)
        if sorted(vistos) != list(range(self.n)):
            faltan = sorted(set(range(self.n)) - set(vistos))
            sobran = len(vistos) - len(set(vistos))
            errores.append(f"puntos almacenados inconsistentes: faltan={faltan[:10]} duplicados={sobran}")
        return errores
