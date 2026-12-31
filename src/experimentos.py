from __future__ import annotations

import time
from typing import Callable

import numpy as np
import pandas as pd

from . import config as cfg
from . import datos
from .busqueda import (consulta_knn, consulta_rango, fuerza_bruta_knn,
                       fuerza_bruta_rango, resultados_iguales)
from .metricas import chebyshev, euclidiana, levenshtein, manhattan, verificar_axiomas
from .mvpt import MVPT
from .util import a_python, guardar_csv, guardar_json

Reps = cfg.REPETICIONES_TIEMPO


def _par_min(f_m, f_b, reps: int = Reps):
    res_m, res_b = f_m(), f_b()
    t_m = t_b = float("inf")
    for _ in range(max(1, reps)):
        t0 = time.perf_counter()
        res_m = f_m()
        t_m = min(t_m, time.perf_counter() - t0)
        t0 = time.perf_counter()
        res_b = f_b()
        t_b = min(t_b, time.perf_counter() - t0)
    return res_m, t_m, res_b, t_b


def _min_tiempo(f, reps: int = Reps):
    f()
    mejor, res = float("inf"), None
    for _ in range(max(1, reps)):
        t0 = time.perf_counter()
        res = f()
        mejor = min(mejor, time.perf_counter() - t0)
    return res, mejor


def experimento_axiomas(info_toy: dict, digitos: dict, cadenas: dict) -> list[dict]:
    X_toy = info_toy["X"]
    X_dig = [tuple(map(float, fila)) for fila in digitos["X_idx"][:30]]
    casos = [
        ("Euclidiana (L2)", "euclidiana", euclidiana, X_toy,
         "15 puntos del toy en R²", None),
        ("Manhattan (L1)", "manhattan", manhattan, X_toy,
         "15 puntos del toy en R²", None),
        ("Chebyshev (L∞)", "chebyshev", chebyshev, X_toy,
         "15 puntos del toy en R²", None),
        ("Levenshtein (edición)", "levenshtein", levenshtein, cadenas["items"][:12],
         "12 códigos textuales", None),
        ("Euclidiana (L2)", "euclidiana", euclidiana, X_dig,
         "30 imágenes de dígitos (64D)", 6000),
    ]
    filas = []
    for nombre, clave, dist, elementos, descripcion, max_triples in casos:
        r = verificar_axiomas(dist, elementos, max_triples=max_triples)
        fila = {"metrica": nombre, "clave": clave, "conjunto": descripcion, **r}
        filas.append(fila)
    df = pd.DataFrame(filas)
    guardar_csv(cfg.RES_DIR / "axiomas.csv", df)
    guardar_json(cfg.RES_DIR / "axiomas.json", filas)
    return filas


def experimento_toy(info_toy: dict) -> dict:
    t = MVPT(info_toy["X"], euclidiana, k=cfg.TOY_K, p=cfg.TOY_P, ids=info_toy["ids"],
             registrar_traza=True)
    errores = t.validar_estructura()
    exportado = t.exportar_dict()
    guardar_json(cfg.RES_DIR / "toy_arbol.json", exportado)

    q = info_toy["q"]
    dist_q = sorted(((float(euclidiana(q, x)), info_toy["ids"][i]) for i, x in enumerate(info_toy["X"])))
    traza_r: list[dict] = []
    rr = consulta_rango(t, q, info_toy["radio"], traza=traza_r)
    bf_r = fuerza_bruta_rango(t, q, info_toy["radio"])
    res_r = [{"id": t.ids[i], "dist": round(d, 4)} for i, d in rr.resultados]
    traza_k: list[dict] = []
    rk = consulta_knn(t, q, info_toy["k_knn"], traza=traza_k)
    bf_k = fuerza_bruta_knn(t, q, info_toy["k_knn"])
    res_k = [{"id": t.ids[i], "dist": round(d, 4)} for i, d in rk.resultados]

    toy = {
        "n": t.n, "k": cfg.TOY_K, "p": cfg.TOY_P,
        "consulta": {"x": q[0], "y": q[1]},
        "propiedades": t.propiedades(),
        "errores_estructura": errores,
        "rango": {"radio": info_toy["radio"], "resultado": res_r, "stats": rr.stats,
                  "igual_que_fuerza_bruta": resultados_iguales(rr, bf_r), "traza": traza_r,
                  "fuerza_bruta_dist": bf_r.stats["dist_calculos"]},
        "knn": {"k": info_toy["k_knn"], "resultado": res_k, "stats": rk.stats,
                "igual_que_fuerza_bruta": resultados_iguales(rk, bf_k), "traza": traza_k,
                "fuerza_bruta_dist": bf_k.stats["dist_calculos"]},
        "distancias_consulta": [{"id": i, "dist": round(d, 4)} for d, i in dist_q],
        "arbol": exportado["raiz"],
        "traza_construccion": t.traza,
    }
    guardar_json(cfg.RES_DIR / "toy_resultados.json", toy)
    return toy


def _radios_cuantil(arbol: MVPT, q, cuantiles) -> list[tuple[str, float, float]]:
    dq = np.array([arbol.dist(q, item) for item in arbol.items], dtype=float)
    return [(f"{int(round(c * 100))} %", float(np.quantile(dq, c)), float(c)) for c in cuantiles]


def _radios_fijos(radios: list[float]) -> list[tuple[str, float, None]]:
    return [(f"r = {r:g}", float(r), None) for r in radios]


def experimento_validacion(info_toy: dict, digitos: dict, s2d: dict, cadenas: dict) -> list[dict]:
    filas = []
    t_toy = MVPT(info_toy["X"], euclidiana, k=cfg.TOY_K, p=cfg.TOY_P, ids=info_toy["ids"])
    radios = [0.5, 1.5, 3.0, 5.0]
    ks = [1, 4, 8]
    ok_r = ok_k = 0
    for r in radios:
        ok_r += int(resultados_iguales(consulta_rango(t_toy, info_toy["q"], r),
                                       fuerza_bruta_rango(t_toy, info_toy["q"], r)))
    for k in ks:
        ok_k += int(resultados_iguales(consulta_knn(t_toy, info_toy["q"], k),
                                       fuerza_bruta_knn(t_toy, info_toy["q"], k)))
    filas.append({
        "conjunto": "Toy 2D (15 puntos)", "n_indice": t_toy.n, "n_consultas": 1,
        "radios_probados": len(radios), "ks_probados": len(ks),
        "comparaciones_rango": len(radios), "comparaciones_knn": len(ks),
        "fallos_rango": len(radios) - ok_r, "fallos_knn": len(ks) - ok_k,
        "errores_estructura": len(t_toy.validar_estructura()),
        "ok": bool(ok_r == len(radios) and ok_k == len(ks) and not t_toy.validar_estructura()),
    })

    def bloque(nombre: str, X, ids, qs, k: int = 8, p: int = 2, cuantiles=(0.01, 0.05, 0.10),
               ks=(1, 5, 10, 20), radios_fijos=None, metric=euclidiana):
        arbol = MVPT(X, metric, k=k, p=p, ids=ids)
        errs = arbol.validar_estructura()
        comp_r = comp_k = fall_r = fall_k = 0
        for q in qs:
            etiquetas = radios_fijos if radios_fijos is not None else [r for _, r, _ in _radios_cuantil(arbol, q, cuantiles)]
            for r in etiquetas:
                comp_r += 1
                a = consulta_rango(arbol, q, r)
                b = fuerza_bruta_rango(arbol, q, r)
                if not resultados_iguales(a, b):
                    fall_r += 1
            for kk in ks:
                comp_k += 1
                a = consulta_knn(arbol, q, kk)
                b = fuerza_bruta_knn(arbol, q, kk)
                if not resultados_iguales(a, b):
                    fall_k += 1
        fila = {
            "conjunto": nombre, "n_indice": arbol.n, "n_consultas": len(qs),
            "radios_probados": len(radios_fijos) if radios_fijos is not None else len(cuantiles),
            "ks_probados": len(ks),
            "comparaciones_rango": comp_r, "comparaciones_knn": comp_k,
            "fallos_rango": fall_r, "fallos_knn": fall_k,
            "errores_estructura": len(errs),
            "ok": bool(fall_r == 0 and fall_k == 0 and not errs),
        }
        return fila, arbol

    f, _ = bloque("Dígitos 8×8 (real, 64D)", digitos["X_idx"], digitos["ids"], digitos["X_q"])
    filas.append(f)
    f, _ = bloque("Sintético 2D agrupado", s2d["X_idx"], s2d["ids"], s2d["X_q"], ks=(1, 5, 10, 20))
    filas.append(f)
    f, _ = bloque("Códigos textuales (Levenshtein)", cadenas["items"], cadenas["ids"], cadenas["q"],
                  radios_fijos=cfg.RADIOS_CADENAS, ks=(1, 5, 10, 20), metric=levenshtein)
    filas.append(f)

    df = pd.DataFrame(filas)
    guardar_csv(cfg.RES_DIR / "validacion.csv", df)
    return filas


def _bench_consultas(arbol: MVPT, qs, ids_q, nombre: str, d: int | None,
                     radios_fn: Callable, ks: list[int], reps: int = Reps):
    filas_r, filas_k = [], []
    for qi, (q, qid) in enumerate(zip(qs, ids_q)):
        for etiqueta, radio, cuantil in radios_fn(arbol, q):
            res_m, t_m, res_b, t_b = _par_min(
                lambda: consulta_rango(arbol, q, radio),
                lambda: fuerza_bruta_rango(arbol, q, radio), reps)
            filas_r.append({
                "conjunto": nombre, "consulta": qid, "cuantil": cuantil, "etiqueta": etiqueta,
                "radio": radio, "candidatos": len(res_m.resultados),
                "selectividad": len(res_m.resultados) / arbol.n,
                "dist_mvpt": res_m.stats["dist_calculos"], "dist_bf": arbol.n,
                "t_mvpt_ms": 1e3 * t_m, "t_bf_ms": 1e3 * t_b,
                "ramas_podadas": res_m.stats["ramas_podadas"],
                "nodos_visitados": res_m.stats["nodos_visitados"],
                "hojas_visitadas": res_m.stats["hojas_visitadas"],
                "ok": resultados_iguales(res_m, res_b),
            })
        for k in ks:
            res_m, t_m, res_b, t_b = _par_min(
                lambda: consulta_knn(arbol, q, k),
                lambda: fuerza_bruta_knn(arbol, q, k), reps)
            filas_k.append({
                "conjunto": nombre, "consulta": qid, "k": k,
                "dist_mvpt": res_m.stats["dist_calculos"], "dist_bf": arbol.n,
                "t_mvpt_ms": 1e3 * t_m, "t_bf_ms": 1e3 * t_b,
                "ramas_podadas": res_m.stats["ramas_podadas"],
                "nodos_visitados": res_m.stats["nodos_visitados"],
                "hojas_visitadas": res_m.stats["hojas_visitadas"],
                "ok": resultados_iguales(res_m, res_b),
            })
    return pd.DataFrame(filas_r), pd.DataFrame(filas_k)


def _resumir_rango(df: pd.DataFrame, n: int, con_cuantil: bool = True) -> list[dict]:
    out = []
    for etq in df["etiqueta"].drop_duplicates():
        g = df[df["etiqueta"] == etq]
        d = float(g["dist_mvpt"].mean())
        tm, tb = float(g["t_mvpt_ms"].mean()), float(g["t_bf_ms"].mean())
        out.append({
            "etiqueta": etq,
            "cuantil": float(g["cuantil"].iloc[0]) if con_cuantil and pd.notna(g["cuantil"].iloc[0]) else None,
            "radio_medio": float(g["radio"].mean()),
            "selectividad_media": float(g["selectividad"].mean()),
            "candidatos_medios": float(g["candidatos"].mean()),
            "dist_mvpt": d, "dist_bf": float(n),
            "reduccion_pct": 100.0 * (1.0 - d / n),
            "t_mvpt_ms": tm, "t_bf_ms": tb, "speedup": tb / tm if tm > 0 else float("nan"),
            "ramas_podadas": float(g["ramas_podadas"].mean()),
            "hojas_visitadas": float(g["hojas_visitadas"].mean()),
            "exactitud_pct": 100.0 * float(g["ok"].mean()),
        })
    return out


def _resumir_knn(df: pd.DataFrame, n: int) -> list[dict]:
    out = []
    for k in df["k"].drop_duplicates():
        g = df[df["k"] == k]
        d = float(g["dist_mvpt"].mean())
        tm, tb = float(g["t_mvpt_ms"].mean()), float(g["t_bf_ms"].mean())
        out.append({
            "etiqueta": f"k = {int(k)}", "k": int(k),
            "dist_mvpt": d, "dist_bf": float(n),
            "reduccion_pct": 100.0 * (1.0 - d / n),
            "t_mvpt_ms": tm, "t_bf_ms": tb, "speedup": tb / tm if tm > 0 else float("nan"),
            "ramas_podadas": float(g["ramas_podadas"].mean()),
            "hojas_visitadas": float(g["hojas_visitadas"].mean()),
            "exactitud_pct": 100.0 * float(g["ok"].mean()),
        })
    return out


def experimento_benchmarks(info_toy: dict, digitos: dict, s2d: dict, cadenas: dict,
                           arboles: dict) -> dict:
    res: dict = {}
    nq = cfg.N_CONSULTAS_RANGO["digitos"]
    t = arboles["digitos"]
    Xq, idsq = digitos["X_q"][:nq], digitos["ids_q"][:nq]
    dfr, dfk = _bench_consultas(
        t, Xq, idsq, "digitos", 64,
        lambda a, q: _radios_cuantil(a, q, cfg.CUANTILES_RADIO), cfg.KS_KNN)
    guardar_csv(cfg.RES_DIR / "bench_rango_digitos.csv", dfr)
    guardar_csv(cfg.RES_DIR / "bench_knn_digitos.csv", dfk)
    res["digitos"] = {"nombre": "Dígitos 8×8 (real, 64D)", "clave": "digitos", "n_indice": t.n,
                      "n_consultas": nq, "rango": _resumir_rango(dfr, t.n),
                      "knn": _resumir_knn(dfk, t.n)}

    nq = cfg.N_CONSULTAS_RANGO["sintetico"]
    t = arboles["sintetico2d"]
    Xq, idsq = s2d["X_q"][:nq], s2d["ids_q"][:nq]
    dfr, dfk = _bench_consultas(
        t, Xq, idsq, "sintetico2d", 2,
        lambda a, q: _radios_cuantil(a, q, cfg.CUANTILES_RADIO), cfg.KS_KNN)
    guardar_csv(cfg.RES_DIR / "bench_rango_sintetico2d.csv", dfr)
    guardar_csv(cfg.RES_DIR / "bench_knn_sintetico2d.csv", dfk)
    res["sintetico2d"] = {"nombre": "Sintético 2D agrupado", "clave": "sintetico2d", "n_indice": t.n,
                          "n_consultas": nq, "rango": _resumir_rango(dfr, t.n),
                          "knn": _resumir_knn(dfk, t.n)}

    nq = cfg.N_CONSULTAS_RANGO["cadenas"]
    t = arboles["cadenas"]
    qs, idsq = cadenas["q"][:nq], cadenas["ids_q"][:nq]
    dfr, dfk = _bench_consultas(
        t, qs, idsq, "cadenas", None,
        lambda a, q: _radios_fijos(cfg.RADIOS_CADENAS), cfg.KS_KNN)
    guardar_csv(cfg.RES_DIR / "bench_rango_cadenas.csv", dfr)
    guardar_csv(cfg.RES_DIR / "bench_knn_cadenas.csv", dfk)
    res["cadenas"] = {"nombre": "Códigos textuales (Levenshtein)", "clave": "cadenas", "n_indice": t.n,
                      "n_consultas": nq, "rango": _resumir_rango(dfr, t.n, con_cuantil=False),
                      "knn": _resumir_knn(dfk, t.n)}

    filas = []
    for clave, b in res.items():
        for tipo, filas_t in (("rango", b["rango"]), ("knn", b["knn"])):
            for f in filas_t:
                filas.append({"conjunto": clave, "tipo": tipo, **f})
    guardar_csv(cfg.RES_DIR / "resumen_bench.csv", pd.DataFrame(filas))
    return res


def experimento_sensibilidad(digitos: dict) -> dict:
    nq = cfg.SENS_N_CONSULTAS
    Xq = digitos["X_q"][:nq]
    kq = cfg.SENS_KNN_K
    res = {"k": [], "p": []}

    def evaluar(t: MVPT) -> tuple[float, float, float]:
        d_m, t_m, t_b = [], [], []
        for q in Xq:
            rm, tm, rb, tb = _par_min(lambda: consulta_knn(t, q, kq),
                                      lambda: fuerza_bruta_knn(t, q, kq), Reps)
            d_m.append(rm.stats["dist_calculos"])
            t_m.append(tm)
            t_b.append(tb)
        return float(np.mean(d_m)), 1e3 * float(np.mean(t_m)), 1e3 * float(np.mean(t_b))

    for kv in cfg.SENS_K:
        t, t_build = _min_tiempo(lambda: MVPT(digitos["X_idx"], euclidiana, k=kv, p=2), 3)
        p_ = t.propiedades()
        errores = len(t.validar_estructura())
        dm, tm, tb = evaluar(t)
        res["k"].append({
            "k": kv, "p": t.p, "altura": p_["altura"], "nodos_internos": p_["nodos_internos"],
            "errores_estructura": errores,
            "hojas": p_["hojas"], "dist_construccion": p_["dist_construccion"],
            "t_construccion_ms": 1e3 * t_build,
            "distancias_precomputadas": p_["distancias_precomputadas_hoja"],
            "knn_k": kq, "dist_mvpt": dm, "dist_bf": t.n,
            "reduccion_pct": 100.0 * (1.0 - dm / t.n),
            "t_mvpt_ms": tm, "t_bf_ms": tb, "speedup": tb / tm if tm > 0 else float("nan"),
        })
    guardar_csv(cfg.RES_DIR / "sensibilidad_k.csv", pd.DataFrame(res["k"]))

    for pv in cfg.SENS_P:
        t, t_build = _min_tiempo(lambda: MVPT(digitos["X_idx"], euclidiana, k=8, p=pv), 3)
        p_ = t.propiedades()
        errores = len(t.validar_estructura())
        dm, tm, tb = evaluar(t)
        res["p"].append({
            "p": pv, "k": t.k, "altura": p_["altura"], "nodos_internos": p_["nodos_internos"],
            "errores_estructura": errores,
            "hojas": p_["hojas"], "dist_construccion": p_["dist_construccion"],
            "t_construccion_ms": 1e3 * t_build,
            "distancias_precomputadas": p_["distancias_precomputadas_hoja"],
            "knn_k": kq, "dist_mvpt": dm, "dist_bf": t.n,
            "reduccion_pct": 100.0 * (1.0 - dm / t.n),
            "t_mvpt_ms": tm, "t_bf_ms": tb, "speedup": tb / tm if tm > 0 else float("nan"),
        })
    guardar_csv(cfg.RES_DIR / "sensibilidad_p.csv", pd.DataFrame(res["p"]))
    return res


def experimento_dimensionalidad() -> list[dict]:
    filas = []
    n, nq = cfg.DIM_N_INDICE, cfg.DIM_N_CONSULTA
    kq = cfg.DIM_KNN_K
    cuantil = cfg.DIM_CUANTIL_RANGO
    for distribucion in ("uniforme", "agrupada"):
        for d in cfg.DIMENSIONES:
            X_idx, X_q = datos.generar_sintetico_d(d, n, nq, distribucion)
            t, t_build = _min_tiempo(lambda: MVPT(X_idx, euclidiana, k=cfg.MVPT_K, p=cfg.MVPT_P), 3)
            p_ = t.propiedades()
            errores = len(t.validar_estructura())
            dist_k, tk_m, tk_b = [], [], []
            dist_r, tr_m, tr_b, sel = [], [], [], []
            contrastes, cvs = [], []
            for q in X_q:
                dq = np.array([t.dist(q, item) for item in t.items], dtype=float)
                contrastes.append((dq.max() - dq.min()) / max(dq.min(), 1e-12))
                cvs.append(dq.std() / dq.mean())
                radio = float(np.quantile(dq, cuantil))
                rm, tm, rb, tb = _par_min(lambda: consulta_knn(t, q, kq),
                                          lambda: fuerza_bruta_knn(t, q, kq), Reps)
                dist_k.append(rm.stats["dist_calculos"]); tk_m.append(tm); tk_b.append(tb)
                rm, tm, rb, tb = _par_min(lambda: consulta_rango(t, q, radio),
                                          lambda: fuerza_bruta_rango(t, q, radio), Reps)
                dist_r.append(rm.stats["dist_calculos"]); tr_m.append(tm); tr_b.append(tb)
                sel.append(len(rm.resultados) / t.n)
            dk, dr = float(np.mean(dist_k)), float(np.mean(dist_r))
            tkm, tkb = 1e3 * float(np.mean(tk_m)), 1e3 * float(np.mean(tk_b))
            trm, trb = 1e3 * float(np.mean(tr_m)), 1e3 * float(np.mean(tr_b))
            filas.append({
                "distribucion": distribucion, "d": d, "n": n, "n_consultas": nq,
                "altura": p_["altura"], "hojas": p_["hojas"],
                "errores_estructura": errores,
                "dist_construccion": p_["dist_construccion"],
                "t_construccion_ms": 1e3 * t_build,
                "contraste_relativo": float(np.mean(contrastes)),
                "cv_distancias": float(np.mean(cvs)),
                "knn_k": kq, "knn_dist_mvpt": dk, "knn_ratio": dk / t.n,
                "knn_t_mvpt_ms": tkm, "knn_t_bf_ms": tkb,
                "knn_speedup": tkb / tkm if tkm > 0 else float("nan"),
                "rango_cuantil": cuantil, "rango_selectividad": float(np.mean(sel)),
                "rango_dist_mvpt": dr, "rango_ratio": dr / t.n,
                "rango_t_mvpt_ms": trm, "rango_t_bf_ms": trb,
                "rango_speedup": trb / trm if trm > 0 else float("nan"),
            })
            print(f"  [dim] {distribucion:9s} d={d:3d} knn_dist={dk:7.1f} ({dk / t.n:5.1%}) "
                  f"t={tkm:6.2f} vs {tkb:6.2f} ms | rango dist={dr:7.1f} ({dr / t.n:5.1%})")
    df = pd.DataFrame(filas)
    guardar_csv(cfg.RES_DIR / "dimensionalidad.csv", df)
    return filas


def experimento_escalabilidad() -> list[dict]:
    filas = []
    nq = cfg.ESC_N_CONSULTA
    kq = cfg.ESC_KNN_K
    cuantil = cfg.ESC_CUANTIL_RANGO
    for n in cfg.ESC_N_INDICE:
        X_idx, X_q = datos.generar_sintetico_d(cfg.ESC_D, n, nq, "agrupada")
        t, t_build = _min_tiempo(lambda: MVPT(X_idx, euclidiana, k=cfg.MVPT_K, p=cfg.MVPT_P), 3)
        p_ = t.propiedades()
        errores = len(t.validar_estructura())
        dist_k, tk_m, tk_b = [], [], []
        dist_r, tr_m, tr_b, sel = [], [], [], []
        for q in X_q:
            dq = np.array([t.dist(q, item) for item in t.items], dtype=float)
            radio = float(np.quantile(dq, cuantil))
            rm, tm, rb, tb = _par_min(lambda: consulta_knn(t, q, kq),
                                      lambda: fuerza_bruta_knn(t, q, kq), Reps)
            dist_k.append(rm.stats["dist_calculos"]); tk_m.append(tm); tk_b.append(tb)
            rm, tm, rb, tb = _par_min(lambda: consulta_rango(t, q, radio),
                                      lambda: fuerza_bruta_rango(t, q, radio), Reps)
            dist_r.append(rm.stats["dist_calculos"]); tr_m.append(tm); tr_b.append(tb)
            sel.append(len(rm.resultados) / t.n)
        dk, dr = float(np.mean(dist_k)), float(np.mean(dist_r))
        tkm, tkb = 1e3 * float(np.mean(tk_m)), 1e3 * float(np.mean(tk_b))
        trm, trb = 1e3 * float(np.mean(tr_m)), 1e3 * float(np.mean(tr_b))
        filas.append({
            "n": n, "d": cfg.ESC_D, "n_consultas": nq, "altura": p_["altura"], "hojas": p_["hojas"],
            "errores_estructura": errores,
            "dist_construccion": p_["dist_construccion"], "t_construccion_ms": 1e3 * t_build,
            "knn_k": kq, "knn_dist_mvpt": dk, "knn_ratio": dk / t.n, "knn_dist_bf": t.n,
            "knn_t_mvpt_ms": tkm, "knn_t_bf_ms": tkb,
            "knn_speedup": tkb / tkm if tkm > 0 else float("nan"),
            "rango_cuantil": cuantil, "rango_selectividad": float(np.mean(sel)),
            "rango_dist_mvpt": dr, "rango_ratio": dr / t.n, "rango_dist_bf": t.n,
            "rango_t_mvpt_ms": trm, "rango_t_bf_ms": trb,
            "rango_speedup": trb / trm if trm > 0 else float("nan"),
        })
        print(f"  [esc] n={n:5d} build={1e3 * t_build:7.2f} ms dist_build={p_['dist_construccion']:6d} "
              f"knn5 dist={dk:7.1f} t={tkm:6.2f} vs {tkb:6.2f} ms")
    df = pd.DataFrame(filas)
    guardar_csv(cfg.RES_DIR / "escalabilidad.csv", df)
    return filas


def _fila_arbol(nombre: str, t: MVPT, d, t_construccion_ms: float | None = None) -> dict:
    p = t.propiedades()
    return {
        "conjunto": nombre, "n": p["n"], "d": d, "k": p["k"], "p": p["p"],
        "altura": p["altura"], "nodos_totales": p["nodos_totales"],
        "nodos_internos": p["nodos_internos"], "hojas": p["hojas"],
        "vps_internos": p["vps_internos"], "vps_hoja": p["vps_hoja"],
        "puntos_regulares_hoja": p["puntos_regulares_hoja"],
        "puntos_almacenados": p["puntos_almacenados"],
        "max_puntos_regulares_hoja": p["max_puntos_regulares_hoja"],
        "min_puntos_regulares_hoja": p["min_puntos_regulares_hoja"],
        "media_puntos_regulares_hoja": p["media_puntos_regulares_hoja"],
        "distancias_precomputadas_hoja": p["distancias_precomputadas_hoja"],
        "flotantes_umbral": p["flotantes_umbral"],
        "dist_construccion": p["dist_construccion"],
        "t_construccion_ms": (1e3 * p["tiempo_construccion_s"]) if t_construccion_ms is None else float(t_construccion_ms),
        "errores_estructura": len(t.validar_estructura()),
    }


def construir_arboles(info_toy: dict, digitos: dict, s2d: dict, cadenas: dict) -> dict:
    t_toy, tb_toy = _min_tiempo(lambda: MVPT(info_toy["X"], euclidiana, k=cfg.TOY_K, p=cfg.TOY_P,
                                             ids=info_toy["ids"]), 5)
    t_dig, tb_dig = _min_tiempo(lambda: MVPT(digitos["X_idx"], euclidiana, k=cfg.MVPT_K, p=cfg.MVPT_P,
                                             ids=digitos["ids"]), 3)
    t_s2d, tb_s2d = _min_tiempo(lambda: MVPT(s2d["X_idx"], euclidiana, k=cfg.MVPT_K, p=cfg.MVPT_P,
                                             ids=s2d["ids"]), 3)
    t_cad, tb_cad = _min_tiempo(lambda: MVPT(cadenas["items"], levenshtein, k=cfg.MVPT_K, p=cfg.MVPT_P,
                                             ids=cadenas["ids"]), 3)
    filas = [
        _fila_arbol("Toy 2D", t_toy, 2, 1e3 * tb_toy),
        _fila_arbol("Dígitos 8×8 (real)", t_dig, 64, 1e3 * tb_dig),
        _fila_arbol("Sintético 2D agrupado", t_s2d, 2, 1e3 * tb_s2d),
        _fila_arbol("Códigos textuales (Levenshtein)", t_cad, "variable", 1e3 * tb_cad),
    ]
    df = pd.DataFrame(filas)
    guardar_csv(cfg.RES_DIR / "construccion.csv", df)
    return {"toy": t_toy, "digitos": t_dig, "sintetico2d": t_s2d, "cadenas": t_cad}


def ejecutar_todo(verbose: bool = True) -> dict:
    t0 = time.perf_counter()
    def log(msg):
        if verbose:
            print(f"[{time.perf_counter() - t0:6.1f} s] {msg}", flush=True)

    log("Preparando datos en datos/")
    info_toy = datos.preparar_toy()
    digitos = datos.preparar_digitos()
    s2d = datos.generar_sintetico_2d()
    cadenas = datos.generar_cadenas()

    log("Fase 1: verificación de axiomas")
    axiomas = experimento_axiomas(info_toy, digitos, cadenas)

    log("Fase 2-3: ejemplo tutorial con traza")
    toy = experimento_toy(info_toy)

    log("Fase 2: construcción de árboles principales")
    arboles = construir_arboles(info_toy, digitos, s2d, cadenas)

    log("Fase 5: validación MVPT vs fuerza bruta")
    validacion = experimento_validacion(info_toy, digitos, s2d, cadenas)

    log("Fase 6: benchmark de consultas (dígitos, sintético 2D, cadenas)")
    bench = experimento_benchmarks(info_toy, digitos, s2d, cadenas, arboles)

    log("Fase 6: sensibilidad a k y p (dígitos)")
    sens = experimento_sensibilidad(digitos)

    log("Fase 6: dimensionalidad")
    dim = experimento_dimensionalidad()

    log("Fase 6: escalabilidad")
    esc = experimento_escalabilidad()

    resumen = {
        "semilla": cfg.SEED,
        "config": {
            "MVPT_K": cfg.MVPT_K, "MVPT_P": cfg.MVPT_P, "TOY_K": cfg.TOY_K, "TOY_P": cfg.TOY_P,
            "n_consultas": {"digitos": cfg.N_CONSULTAS_RANGO["digitos"],
                            "sintetico2d": cfg.N_CONSULTAS_RANGO["sintetico"],
                            "cadenas": cfg.N_CONSULTAS_RANGO["cadenas"]},
            "cuantiles_radio": cfg.CUANTILES_RADIO, "radios_cadenas": cfg.RADIOS_CADENAS,
            "ks_knn": cfg.KS_KNN, "repeticiones_tiempo": cfg.REPETICIONES_TIEMPO,
        },
        "axiomas": axiomas,
        "toy": {k: v for k, v in toy.items() if k not in ("traza_construccion", "arbol")},
        "validacion": validacion,
        "arboles": pd.read_csv(cfg.RES_DIR / "construccion.csv").to_dict(orient="records"),
        "bench": bench,
        "sensibilidad": sens,
        "dimensionalidad": dim,
        "escalabilidad": esc,
    }
    guardar_json(cfg.RES_DIR / "resumen.json", resumen)
    log("Listo: resumen.json y CSV/JSON en resultados/")
    return a_python(resumen)


if __name__ == "__main__":
    ejecutar_todo()
