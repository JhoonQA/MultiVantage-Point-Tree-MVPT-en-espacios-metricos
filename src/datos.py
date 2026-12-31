from __future__ import annotations

import numpy as np

from . import config as cfg
from .util import guardar_json

SILABAS = ["ba", "be", "bi", "bo", "bu", "ca", "co", "cu", "da", "de", "di", "do",
           "fa", "fe", "fi", "fo", "ga", "go", "la", "le", "li", "lo", "lu", "ma",
           "me", "mi", "mo", "na", "ne", "ni", "no", "pa", "pe", "pi", "po", "ra",
           "re", "ri", "ro", "sa", "se", "si", "so", "ta", "te", "ti", "to", "va",
           "ve", "vi", "za", "zo"]


def preparar_toy() -> dict:
    ids = [p[0] for p in cfg.TOY_PUNTOS]
    X = [(float(p[1]), float(p[2])) for p in cfg.TOY_PUNTOS]
    lineas = ["id,x,y"] + [f"{i},{x:.1f},{y:.1f}" for i, (x, y) in zip(ids, X)]
    (cfg.DATA_DIR / "toy_puntos.csv").write_text("\n".join(lineas) + "\n", encoding="utf-8")
    guardar_json(cfg.DATA_DIR / "toy_consulta.json", {
        "consulta": {"x": cfg.TOY_Q[0], "y": cfg.TOY_Q[1]},
        "radio": cfg.TOY_RADIO, "k": cfg.TOY_KNN_K,
        "nota": "Toy didáctico de 15 puntos; consulta externa al conjunto.",
    })
    return {"ids": ids, "X": X, "q": cfg.TOY_Q, "radio": cfg.TOY_RADIO, "k_knn": cfg.TOY_KNN_K}


def preparar_digitos() -> dict:
    from sklearn.datasets import load_digits

    d = load_digits()
    X = d.data.astype(float)
    y = d.target.astype(int)
    rng = np.random.default_rng(cfg.DIGITOS_SEMILLA_MEZCLA)
    perm = rng.permutation(len(X))
    n_idx = cfg.DIGITOS_N_INDICE
    idx, qidx = perm[:n_idx], perm[n_idx:]
    X_idx, y_idx = X[idx], y[idx]
    X_q, y_q = X[qidx], y[qidx]

    cols = [f"p{j}" for j in range(X.shape[1])]
    cab = "id," + ",".join(cols) + ",clase"
    filas_i = [f"img{orig:04d}," + ",".join(f"{v:.0f}" for v in X_idx[i]) + f",{y_idx[i]}"
               for i, orig in enumerate(idx)]
    filas_q = [f"q{orig:04d}," + ",".join(f"{v:.0f}" for v in X_q[i]) + f",{y_q[i]}"
               for i, orig in enumerate(qidx)]
    (cfg.DATA_DIR / "digitos_indice.csv").write_text(cab + "\n" + "\n".join(filas_i) + "\n", encoding="utf-8")
    (cfg.DATA_DIR / "digitos_consulta.csv").write_text(cab + "\n" + "\n".join(filas_q) + "\n", encoding="utf-8")
    guardar_json(cfg.DATA_DIR / "digitos_meta.json", {
        "origen": "sklearn.datasets.load_digits (UCI Optical Recognition of Handwritten Digits)",
        "n_total": int(len(X)), "n_indice": int(len(X_idx)), "n_consulta": int(len(X_q)),
        "dimensiones": int(X.shape[1]), "clases": sorted(int(c) for c in np.unique(y)),
        "semilla_mezcla": cfg.DIGITOS_SEMILLA_MEZCLA,
        "nota": "Cada fila es una imagen 8x8 aplanada (64 valores enteros 0..16); la clase es el dígito 0..9.",
    })
    return {
        "X_idx": X_idx, "y_idx": y_idx, "X_q": X_q, "y_q": y_q,
        "ids": [f"img{orig:04d}" for orig in idx],
        "ids_q": [f"q{orig:04d}" for orig in qidx],
        "nombre": "Dígitos 8×8 (real, 64D)",
    }


def _nube_agrupada(rng: np.random.Generator, n: int, d: int, n_grupos: int, sigma: float,
                   sep: float) -> tuple[np.ndarray, np.ndarray]:
    centros = np.zeros((n_grupos, d))
    if d == 2 and n_grupos == 9:
        base = [(-sep, -sep), (0.0, -sep), (sep, -sep),
                (-sep, 0.0), (0.0, 0.0), (sep, 0.0),
                (-sep, sep), (0.0, sep), (sep, sep)]
        centros = np.array(base, dtype=float) + rng.normal(0.0, sep * 0.06, size=(n_grupos, d))
    else:
        for g in range(n_grupos):
            for j in range(d):
                signo = 1.0 if ((g >> (j % max(d, 1))) & 1) else -1.0
                centros[g, j] = signo * sep / 2.0 + rng.normal(0.0, sep * 0.06)
    etiquetas = rng.integers(0, n_grupos, size=n)
    X = centros[etiquetas] + rng.normal(0.0, sigma, size=(n, d))
    return X, etiquetas


def generar_sintetico_2d(n_indice: int | None = None, n_consulta: int | None = None,
                         semilla: int = cfg.SEED) -> dict:
    rng = np.random.default_rng(semilla)
    n_indice = cfg.SINT_N_INDICE if n_indice is None else n_indice
    n_consulta = cfg.SINT_N_CONSULTA if n_consulta is None else n_consulta
    X_idx, g_idx = _nube_agrupada(rng, n_indice, 2, cfg.SINT_CLUSTERS, cfg.SINT_SIGMA, cfg.SINT_SEP)
    X_q, g_q = _nube_agrupada(rng, n_consulta, 2, cfg.SINT_CLUSTERS, cfg.SINT_SIGMA, cfg.SINT_SEP)
    ids = [f"s{i:04d}" for i in range(n_indice)]
    ids_q = [f"sq{i:03d}" for i in range(n_consulta)]
    (cfg.DATA_DIR / "sintetico2d_indice.csv").write_text(
        "id,x,y,grupo\n" + "\n".join(f"{ids[i]},{X_idx[i,0]:.4f},{X_idx[i,1]:.4f},{g_idx[i]}"
                                    for i in range(n_indice)) + "\n", encoding="utf-8")
    (cfg.DATA_DIR / "sintetico2d_consulta.csv").write_text(
        "id,x,y,grupo\n" + "\n".join(f"{ids_q[i]},{X_q[i,0]:.4f},{X_q[i,1]:.4f},{g_q[i]}"
                                    for i in range(n_consulta)) + "\n", encoding="utf-8")
    guardar_json(cfg.DATA_DIR / "sintetico2d_meta.json", {
        "n_indice": n_indice, "n_consulta": n_consulta, "dimensiones": 2,
        "grupos": cfg.SINT_CLUSTERS, "sigma": cfg.SINT_SIGMA, "separacion": cfg.SINT_SEP,
        "semilla": semilla,
        "nota": "Mezcla de 9 gaussianas 2D (retícula 3x3 implícita en los signos de los centros).",
    })
    return {
        "X_idx": [tuple(map(float, fila)) for fila in X_idx], "y_idx": g_idx,
        "X_q": [tuple(map(float, fila)) for fila in X_q], "y_q": g_q,
        "ids": ids, "ids_q": ids_q, "nombre": "Sintético 2D agrupado",
    }


def generar_sintetico_d(d: int, n_indice: int, n_consulta: int, distribucion: str = "uniforme",
                        semilla: int = cfg.SEED) -> tuple[list[tuple[float, ...]], list[tuple[float, ...]]]:
    rng = np.random.default_rng(semilla + 1009 * d + (0 if distribucion == "uniforme" else 7))
    if distribucion == "uniforme":
        X_idx = rng.random((n_indice, d))
        X_q = rng.random((n_consulta, d))
    elif distribucion == "agrupada":
        X_idx, _ = _nube_agrupada(rng, n_indice, d, 16, 0.35, 1.2)
        X_q, _ = _nube_agrupada(rng, n_consulta, d, 16, 0.35, 1.2)
    else:
        raise ValueError("distribucion debe ser 'uniforme' o 'agrupada'")
    return [tuple(map(float, f)) for f in X_idx], [tuple(map(float, f)) for f in X_q]


def generar_cadenas(n_indice: int | None = None, n_consulta: int | None = None,
                    semilla: int = cfg.SEED) -> dict:
    rng = np.random.default_rng(semilla)
    n_indice = cfg.CAD_N_INDICE if n_indice is None else n_indice
    n_consulta = cfg.CAD_N_CONSULTA if n_consulta is None else n_consulta
    alfabeto = "abcdefghijklmnopqrstuvwxyz"

    def palabra() -> str:
        ns = int(rng.integers(2, 6))
        return "".join(SILABAS[int(rng.integers(0, len(SILABAS)))] for _ in range(ns))

    indice = [palabra() for _ in range(n_indice)]

    def editar(s: str, n_ed: int) -> str:
        s = list(s)
        for _ in range(n_ed):
            op = int(rng.integers(0, 3))
            if op == 0 and s:
                s[int(rng.integers(0, len(s)))] = alfabeto[int(rng.integers(0, 26))]
            elif op == 1 and len(s) > 2:
                s.pop(int(rng.integers(0, len(s))))
            else:
                s.insert(int(rng.integers(0, len(s) + 1)), alfabeto[int(rng.integers(0, 26))])
        return "".join(s)

    consulta = []
    for i in range(n_consulta):
        base = indice[int(rng.integers(0, n_indice))]
        consulta.append(editar(base, int(rng.integers(1, 3))))

    ids = [f"c{i:04d}" for i in range(n_indice)]
    ids_q = [f"cq{i:03d}" for i in range(n_consulta)]
    (cfg.DATA_DIR / "cadenas_indice.csv").write_text(
        "id,cadena\n" + "\n".join(f"{ids[i]},{s}" for i, s in enumerate(indice)) + "\n", encoding="utf-8")
    (cfg.DATA_DIR / "cadenas_consulta.csv").write_text(
        "id,cadena\n" + "\n".join(f"{ids_q[i]},{s}" for i, s in enumerate(consulta)) + "\n", encoding="utf-8")
    guardar_json(cfg.DATA_DIR / "cadenas_meta.json", {
        "n_indice": n_indice, "n_consulta": n_consulta, "semilla": semilla,
        "construccion": "palabras de 2 a 5 sílabas; consultas = palabra del índice con 1 o 2 ediciones",
        "nota": "Conjunto sintético para la métrica de edición (Levenshtein); no usa coordenadas.",
    })
    return {"items": indice, "q": consulta, "ids": ids, "ids_q": ids_q,
            "nombre": "Códigos textuales (Levenshtein)"}


def preparar_todo() -> dict:
    toy = preparar_toy()
    digitos = preparar_digitos()
    s2d = generar_sintetico_2d()
    cadenas = generar_cadenas()
    return {"toy": toy, "digitos": digitos, "sintetico2d": s2d, "cadenas": cadenas}


if __name__ == "__main__":
    info = preparar_todo()
    for k, v in info.items():
        print(k, len(v.get("ids", [])), "elementos")
