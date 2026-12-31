from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle

from . import config as cfg
from . import datos
from .metricas import euclidiana
from .mvpt import MVPT
from .util import cargar_json

NAVY = cfg.AZUL
BLUE = cfg.AZUL_MED
TEAL = cfg.TEAL
ORANGE = cfg.NARANJA
RED = cfg.ROJO
GREEN = cfg.VERDE
GRAY = cfg.GRIS
LIGHT = cfg.GRIS_CLARO
DARK = cfg.NEGRO

REGION_COLORS = ["#DCE8F7", "#FCE9D4", "#D6ECEC", "#F8DCDC"]
GRUPO_COLORS = ["#2E75B6", "#D97706", "#1F7A7A", "#B91C1C"]
HATCH_COLOR = "#6B7280"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.titlesize": 12.0, "axes.titleweight": "bold", "axes.titlecolor": NAVY,
    "axes.labelsize": 10.5, "axes.labelcolor": DARK,
    "axes.edgecolor": "#9CA3AF", "axes.linewidth": 0.8,
    "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": "#374151", "ytick.color": "#374151", "xtick.labelsize": 9.8,
    "ytick.labelsize": 9.8, "legend.frameon": False, "legend.fontsize": 9.2,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.color": DARK,
})

COORDS = {n: (x, y) for n, x, y in cfg.TOY_PUNTOS}


def _guardar(fig, nombre: str, dpi: int = 200, carpeta: Path | None = None) -> str:
    base = Path(carpeta) if carpeta is not None else cfg.FIG_DIR
    base.mkdir(parents=True, exist_ok=True)
    ruta = base / nombre
    fig.savefig(ruta, dpi=dpi, bbox_inches="tight", facecolor="white", pad_inches=0.10)
    plt.close(fig)
    return str(ruta)


def _rejilla_particion(root: dict, nx: int = 640, ny: int = 560, margen: float = 0.7):
    xs = [p[1] for p in cfg.TOY_PUNTOS]
    ys = [p[2] for p in cfg.TOY_PUNTOS]
    gx = np.linspace(min(xs) - margen, max(xs) + margen, nx)
    gy = np.linspace(min(ys) - margen, max(ys) + margen, ny)
    GX, GY = np.meshgrid(gx, gy)
    x1, y1 = COORDS[root["sv1"]]
    x2, y2 = COORDS[root["sv2"]]
    d1 = np.hypot(GX - x1, GY - y1)
    d2 = np.hypot(GX - x2, GY - y2)
    b1 = 0.5 * (root["m1"] + root["m1_lejos"])
    b2 = [0.5 * (root["m2"][i] + root["m2_lejos"][i]) for i in range(2)]
    s1 = (d1 > b1).astype(int)
    s2 = np.where(s1 == 0, (d2 > b2[0]).astype(int), (d2 > b2[1]).astype(int))
    return GX, GY, 2 * s1 + s2, b1, b2


def _clasificar_toy(root: dict) -> dict:
    vpi = {root["sv1"]: 0, root["sv2"]: 0}
    vph, reg, grupo, hojas_info = {}, {}, {}, []
    for c, h in enumerate(root["hijos"]):
        if h is None:
            continue
        vph[h["sv1"]] = c
        if h["sv2"] is not None:
            vph[h["sv2"]] = c
        for p in h["puntos"]:
            reg[p["id"]] = c
        for i in [h["sv1"]] + ([h["sv2"]] if h["sv2"] is not None else []) + [p["id"] for p in h["puntos"]]:
            grupo[i] = c
        hojas_info.append({"slot": c, "nodo": h, "vps": [h["sv1"]] + ([h["sv2"]] if h["sv2"] is not None else [])})
    return {"vpi": vpi, "vph": vph, "reg": reg, "grupo": grupo, "hojas": hojas_info}


def _dibujar_puntos_toy(ax, root, *, resaltar=(), alpha_base=1.0, tam=1.0, etiquetas=True,
                        atenidos=(), sin_etiquetas=()):
    cl = _clasificar_toy(root)
    for nombre, (x, y) in COORDS.items():
        if nombre in atenidos:
            continue
        c = cl["grupo"].get(nombre, 0)
        col = GRUPO_COLORS[c]
        if nombre in resaltar:
            ax.scatter([x], [y], s=225 * tam, marker="o", facecolors=col, edgecolors="#111827",
                       linewidths=2.0, zorder=7)
            ax.scatter([x], [y], s=420 * tam, marker="o", facecolors="none", edgecolors="#111827",
                       linewidths=1.0, zorder=6)
        elif nombre in cl["vpi"]:
            ax.scatter([x], [y], s=170 * tam, marker="D", facecolors=col, edgecolors="white",
                       linewidths=1.6, zorder=7)
        elif nombre in cl["vph"]:
            ax.scatter([x], [y], s=95 * tam, marker="s", facecolors=col, edgecolors="white",
                       linewidths=1.4, zorder=7)
        else:
            ax.scatter([x], [y], s=85 * tam, marker="o", facecolors=col, edgecolors="white",
                       linewidths=1.3, zorder=7)
    if etiquetas:
        offs = {"P01": (9, 6), "P02": (8, -14), "P03": (8, 5), "P04": (9, 4), "P05": (8, 3),
                "P06": (9, 3), "P07": (9, -14), "P08": (9, 3), "P09": (9, -15), "P10": (8, 4),
                "P11": (-26, -15), "P12": (-16, 10), "P13": (-8, 11), "P14": (9, 3), "P15": (-28, 4)}
        for nombre, (x, y) in COORDS.items():
            if nombre in atenidos or nombre in sin_etiquetas:
                continue
            dx, dy = offs.get(nombre, (7, 4))
            ax.annotate(nombre, (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=9.0 * tam, color=DARK, fontweight="bold", zorder=9)
    return cl


def _leyenda_marcadores():
    return [
        Line2D([0], [0], marker="D", color="none", markerfacecolor=GRAY, markeredgecolor="white",
               markersize=9, label="VP interno (Sv1, Sv2)"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=GRAY, markeredgecolor="white",
               markersize=8, label="VP de hoja"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY, markeredgecolor="white",
               markersize=8, label="punto regular de hoja"),
    ]


def _panel_texto(ax, titulo: str, lineas: list[str], color_titulo: str = NAVY):
    ax.set_axis_off()
    ax.text(0.0, 0.99, titulo, fontsize=12.0, fontweight="bold", color=color_titulo,
            va="top", ha="left", transform=ax.transAxes)
    ax.text(0.0, 0.905, "\n".join(lineas), fontsize=9.3, va="top", ha="left",
            transform=ax.transAxes, linespacing=1.52, color=DARK)


def fig_toy_espacio(res: dict, *, titulo: str | None = None, nombre: str = "fig_toy_espacio.png",
                    carpeta: Path | None = None) -> str:
    toy = res["toy"]
    q = toy["consulta"]
    X = np.array([(x, y) for _, x, y in cfg.TOY_PUNTOS])
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    dentro = {d["id"] for d in toy["rango"]["resultado"]}
    for i, (pid, x, y) in enumerate(cfg.TOY_PUNTOS):
        col = BLUE if pid in dentro else GRAY
        ax.scatter([x], [y], s=110 if pid in dentro else 62,
                   facecolors=col, edgecolors="white", linewidths=1.2, zorder=5)
        ax.annotate(pid, (x, y), xytext=(8, 4), textcoords="offset points", fontsize=9.2,
                    color=DARK, fontweight="bold")
    for pid, x, y in cfg.TOY_PUNTOS:
        if pid in dentro:
            ax.plot([q["x"], x], [q["y"], y], color=BLUE, lw=1.4, ls="-", zorder=3)
    r = toy["rango"]["radio"]
    ax.add_patch(Circle((q["x"], q["y"]), r, facecolor="#DCE8F7", edgecolor=BLUE,
                        lw=1.8, ls="--", alpha=0.28, zorder=1))
    ax.add_patch(Circle((q["x"], q["y"]), r, facecolor="none", edgecolor=BLUE,
                        lw=1.8, ls="--", zorder=2))
    ax.scatter([q["x"]], [q["y"]], s=240, marker="*", facecolors=ORANGE, edgecolors="#111827",
               linewidths=1.0, zorder=8)
    ax.annotate("Q (5.6, 5.8)", (q["x"], q["y"]), xytext=(10, -17), textcoords="offset points",
                fontsize=10, fontweight="bold", color=ORANGE)
    textos = "\n".join([f"{d['id']}: d(Q, {d['id']}) = {d['dist']:.3f}" for d in toy["rango"]["resultado"]])
    ax.text(0.985, 0.03, f"Bola de radio r = {r:g} centrada en Q\n{textos}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.8,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", lw=0.8))
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(titulo or "Toy: 15 puntos en el plano, consulta externa Q y bola de radio r = 3", pad=10)
    ax.set_aspect("equal"); ax.set_xlim(-0.3, 12.3); ax.set_ylim(0.7, 11.3)
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markersize=9, label="dentro de la bola (d ≤ r)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=GRAY, markersize=7, label="fuera de la bola"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor=ORANGE, markeredgecolor="#111827", markersize=14, label="consulta Q"),
    ], loc="upper left", fontsize=9.2)
    return _guardar(fig, nombre, carpeta=carpeta)


def fig_toy_particion(toy_arbol: dict, *, titulo: str | None = None,
                      nombre: str = "fig_toy_particion.png", carpeta: Path | None = None,
                      m2_base: int = 1) -> str:
    root = toy_arbol["raiz"]
    GX, GY, region, b1, b2 = _rejilla_particion(root)
    fig, ax = plt.subplots(figsize=(9.6, 7.4))
    ax.pcolormesh(GX, GY, region, cmap=ListedColormap(REGION_COLORS), vmin=-0.5, vmax=3.5,
                  shading="auto", zorder=0, alpha=0.95)
    ax.contour(GX, GY, region, levels=[0.5, 1.5, 2.5], colors=["#9CA3AF"], linewidths=1.1, zorder=1)
    t = np.linspace(0, 2 * np.pi, 400)
    x1, y1 = COORDS[root["sv1"]]
    x2, y2 = COORDS[root["sv2"]]
    ax.plot(x1 + root["m1"] * np.cos(t), y1 + root["m1"] * np.sin(t), color=NAVY, lw=1.5, ls="--", zorder=2)
    ax.plot(x2 + b2[0] * np.cos(t), y2 + b2[0] * np.sin(t), color=TEAL, lw=1.3, ls=":", zorder=2)
    ax.plot(x2 + b2[1] * np.cos(t), y2 + b2[1] * np.sin(t), color=TEAL, lw=1.3, ls=":", zorder=2)
    _dibujar_puntos_toy(ax, root, tam=1.0, sin_etiquetas=("P01", "P12"))
    ax.scatter([x1], [y1], s=320, marker="D", facecolors=NAVY, edgecolors="white", lw=1.8, zorder=8)
    ax.scatter([x2], [y2], s=320, marker="D", facecolors=TEAL, edgecolors="white", lw=1.8, zorder=8)
    ax.annotate("Sv1 = P01", (x1, y1), xytext=(10, -18), textcoords="offset points", fontsize=10.5,
                fontweight="bold", color=NAVY)
    ax.annotate("Sv2 = P12", (x2, y2), xytext=(-24, 14), textcoords="offset points", fontsize=10.5,
                fontweight="bold", color=TEAL)
    ax.text(0.015, 0.985,
            "Reglas de partición\n"
            f"Sv1 = P01: cerca si d(p, P01) ≤ M1 = {root['m1']:.3f}\n"
            f"Sv2 = P12: si p está cerca de P01, cerca si d(p, P12) ≤ M2[{m2_base}] = {root['m2'][0]:.3f}\n"
            f"            si p está lejos de P01, cerca si d(p, P12) ≤ M2[{m2_base + 1}] = {root['m2'][1]:.3f}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.9,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#D1D5DB", lw=0.8))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
    ax.set_title(titulo or "Toy: partición del plano en los 4 hijos del nodo raíz (cada hijo es una hoja)", pad=10)
    ax.set_xlim(min(GX[0]), max(GX[0])); ax.set_ylim(min(GY[:, 0]), max(GY[:, 0]))
    etiquetas = ["Hijo 0 · Sv1 cerca, Sv2 cerca", "Hijo 1 · Sv1 cerca, Sv2 lejos",
                 "Hijo 2 · Sv1 lejos, Sv2 cerca", "Hijo 3 · Sv1 lejos, Sv2 lejos"]
    asas = [Patch(facecolor=REGION_COLORS[i], edgecolor="#9CA3AF", label=etiquetas[i]) for i in range(4)]
    asas += _leyenda_marcadores()
    ax.legend(handles=asas, loc="upper center", bbox_to_anchor=(0.5, -0.105), ncol=4, fontsize=8.4,
              handlelength=1.5, columnspacing=1.2)
    return _guardar(fig, nombre, carpeta=carpeta)


def fig_toy_arbol(toy_arbol: dict, *, nombre: str = "fig_toy_arbol.png",
                  carpeta: Path | None = None, m2_base: int = 1) -> str:
    root = toy_arbol["raiz"]
    fig, ax = plt.subplots(figsize=(13.4, 6.6))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 100)

    def caja(x, y, w, h, fc, ec):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=2))

    caja(50, 82, 48, 24, "#EEF3FA", NAVY)
    ax.text(50, 90.5, "Nodo interno 0 (raíz) · n = 15", ha="center", va="center", fontsize=12.5,
            fontweight="bold", color=NAVY)
    ax.text(50, 84.2, f"Sv1 = {root['sv1']}   ·   M1 = {root['m1']:.3f}   (lado lejano: d ≥ {root['m1_lejos']:.3f})",
            ha="center", va="center", fontsize=10.0)
    ax.text(50, 78.8, f"Sv2 = {root['sv2']}   ·   M2[{m2_base}] = {root['m2'][0]:.3f}   ·   "
                      f"M2[{m2_base + 1}] = {root['m2'][1]:.3f}",
            ha="center", va="center", fontsize=10.0)
    ax.text(50, 73.4, "4 hijos (fanout 2² = 4) · se guardan 2 VP + 6 umbrales", ha="center",
            va="center", fontsize=8.8, color=GRAY)

    xs = [13.0, 37.5, 62.5, 87.0]
    nombres = ["cerca / cerca", "cerca / lejos", "lejos / cerca", "lejos / lejos"]
    colores = [BLUE, ORANGE, TEAL, RED]
    for c, h in enumerate(root["hijos"]):
        if h is None:
            continue
        x = xs[c]
        ax.annotate("", xy=(x, 46.5), xytext=(50, 69.8),
                    arrowprops=dict(arrowstyle="-|>", color="#9CA3AF", lw=1.4,
                                    connectionstyle="arc3,rad=0.0"), zorder=1)
        ax.text((50 + x) / 2 + (-2.2 if c < 2 else 2.2), 58.5, nombres[c], ha="center", va="center",
                fontsize=8.8, color=GRAY, rotation=28 if c < 2 else -28)
        caja(x, 32, 22.5, 27, "#F8FAFC", colores[c])
        ax.add_patch(Rectangle((x - 11.25, 42.9), 22.5, 3.2, facecolor=colores[c],
                               edgecolor="none", alpha=0.92, zorder=3))
        ax.text(x, 44.5, f"Hoja nodo {h['id']} · hijo {c} · n = {h['tamano']}", ha="center", va="center",
                fontsize=9.6, fontweight="bold", color="white", zorder=4)
        ax.text(x, 39.6, f"Sv1 = {h['sv1']}   ·   Sv2 = {h['sv2']}", ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=DARK)
        puntos = h["puntos"]
        if puntos:
            for i, p in enumerate(puntos):
                y = 35.4 - i * 6.0
                ax.text(x, y, f"{p['id']}: D1 = {p['d1']:.2f}, D2 = {p['d2']:.2f}\n"
                              f"PATH = [{p['path'][0]:.2f}, {p['path'][1]:.2f}] (a P01, P12)",
                        ha="center", va="center", fontsize=8.0, color=DARK, linespacing=1.35)
        else:
            ax.text(x, 34.0, "sin puntos regulares", ha="center", va="center", fontsize=8.6, color=GRAY)
    ax.text(50, 4.0, "Cada punto se almacena una sola vez: 2 VP internos + 8 VP de hoja + 5 puntos regulares = 15. "
                     "Construcción: 41 evaluaciones de distancia.",
            ha="center", va="center", fontsize=9.6, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#D1D5DB", lw=0.8))
    return _guardar(fig, nombre, dpi=190, carpeta=carpeta)


def _fig_toy_consulta(toy_arbol: dict, toy_res: dict, tipo: str, *, titulo: str | None = None,
                      nombre: str | None = None, carpeta: Path | None = None,
                      panel_texto: bool = True) -> str:
    root = toy_arbol["raiz"]
    q = toy_res["consulta"]
    GX, GY, region, b1, b2 = _rejilla_particion(root)
    if panel_texto:
        fig = plt.figure(figsize=(13.2, 6.9))
        ax = fig.add_axes([0.055, 0.09, 0.50, 0.80])
        axt = fig.add_axes([0.60, 0.04, 0.39, 0.88])
    else:
        fig, ax = plt.subplots(figsize=(8.6, 6.9))
        axt = None
    ax.pcolormesh(GX, GY, region, cmap=ListedColormap(REGION_COLORS), vmin=-0.5, vmax=3.5,
                  shading="auto", zorder=0, alpha=0.50)
    ax.contourf(GX, GY, (region == 1).astype(float), levels=[0.5, 1.5], colors=["#E5E7EB"],
                alpha=0.0, zorder=1)
    ax.contourf(GX, GY, np.ma.masked_where(region != 1, region), levels=[-0.5, 0.5, 3.5],
                colors=["#D1D5DB"], alpha=0.55, zorder=1)
    ax.contour(GX, GY, region, levels=[0.5, 1.5, 2.5], colors=["#9CA3AF"], linewidths=1.0, zorder=2)
    info = toy_res["rango"] if tipo == "rango" else toy_res["knn"]
    res_ids = [d["id"] for d in info["resultado"]]
    cl = _dibujar_puntos_toy(ax, root, resaltar=res_ids, tam=0.92, atenidos=("P01", "P12"))
    ax.scatter(*COORDS["P01"], s=260, marker="D", facecolors=NAVY, edgecolors="white", lw=1.6, zorder=8)
    ax.scatter(*COORDS["P12"], s=260, marker="D", facecolors=TEAL, edgecolors="white", lw=1.6, zorder=8)
    ax.annotate("Sv1 = P01", COORDS["P01"], xytext=(8, 8), textcoords="offset points", fontsize=9.5,
                fontweight="bold", color=NAVY)
    ax.annotate("Sv2 = P12", COORDS["P12"], xytext=(-20, 12), textcoords="offset points", fontsize=9.5,
                fontweight="bold", color=TEAL)
    if tipo == "rango":
        radio = toy_res["rango"]["radio"]
        color_circ = BLUE
    else:
        radio = toy_res["knn"]["resultado"][-1]["dist"]
        color_circ = ORANGE
    ax.add_patch(Circle((q["x"], q["y"]), radio, facecolor="none", edgecolor=color_circ,
                        lw=2.0, ls="--", zorder=5))
    for d in info["resultado"]:
        x, y = COORDS[d["id"]]
        ax.plot([q["x"], x], [q["y"], y], color=color_circ, lw=1.2, alpha=0.8, zorder=4)
    ax.scatter([q["x"]], [q["y"]], s=230, marker="*", facecolors=ORANGE, edgecolors="#111827",
               lw=1.0, zorder=9)
    ax.annotate("Q", (q["x"], q["y"]), xytext=(9, -14), textcoords="offset points", fontsize=10.5,
                fontweight="bold", color=ORANGE)
    ax.text(1.70, 7.35, "Hijo 1\nPODADO", ha="center", va="center", fontsize=10.5, fontweight="bold",
            color="#4B5563", zorder=6,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#9CA3AF", lw=0.8, alpha=0.92))
    ax.set_xlim(min(GX[0]), max(GX[0])); ax.set_ylim(min(GY[:, 0]), max(GY[:, 0]))
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    st = info["stats"]
    if tipo == "rango":
        ax.set_title(titulo or f"Toy · consulta por rango: Q = ({q['x']}, {q['y']}), r = {radio:g}", fontsize=12.5)
        lineas = [
            f"Resultado: {', '.join(res_ids)} (2 puntos).",
            f"Fuerza bruta: 15 distancias; MVPT: {st['dist_calculos']}.",
            "",
            "1) Raíz: d(Q,P01) = 5.012 y d(Q,P12) = 6.096.",
            "     Q queda cerca de ambos VP → se examinan los 4 hijos.",
            "2) Hijo 0 (cerca/cerca): d(Q,P04) = 1.140 y",
            "     d(Q,P05) = 3.689 (VP de hoja); el regular P07",
            "     se evalúa directo: 1.581 ≤ 3 ⇒ dentro.",
            "3) Hijo 1 (cerca de P01, lejos de P12): todo punto",
            "     cumple d(p,P12) ≥ 9.451. Como d(Q,P12) = 6.096,",
            "     d(Q,p) ≥ 9.451 − 6.096 = 3.356 > 3 ⇒ rama podada.",
            "4) Hijo 2 (lejos/cerca): d(Q,P10) = 4.118 y",
            "     d(Q,P14) = 3.225 (fuera). P06: PATH[1] = d(P06,P01)",
            "     = 9.038; |5.012 − 9.038| = 4.026 > 3 ⇒ descartado.",
            "5) Hijo 3 (lejos/lejos): d(Q,P08) = 5.532 y",
            "     d(Q,P13) = 3.046 (fuera). P03: D2 = d(P03,P13)",
            "     = 6.796; |3.046 − 6.796| = 3.749 > 3 ⇒ descartado.",
            "",
            "Total: 8 VP evaluados + 1 distancia directa (P07) = 9.",
        ]
        if axt is not None:
            _panel_texto(axt, "Lectura de la traza (consulta por rango)", lineas)
    else:
        ax.set_title(titulo or f"Toy · consulta k-NN: Q = ({q['x']}, {q['y']}), k = {toy_res['knn']['k']}", fontsize=12.5)
        lineas = [
            "Resultado (k = 4): P04 1.140, P07 1.581,",
            f"P13 3.046, P14 3.225.   τ final = {radio:.3f}.",
            f"Fuerza bruta: 15 distancias; MVPT: {st['dist_calculos']}.",
            "",
            "1) Raíz: P01 (5.012) y P12 (6.096) entran como candidatos.",
            "     Cotas de los hijos: 0 (hijo 0), 1.094 (hijo 3),",
            "     1.479 (hijo 2) y 3.356 (hijo 1); se visitan en ese orden.",
            "2) Hijo 0: VP P04 = 1.140 y P05 = 3.689; el regular P07",
            "     (cota 1.543) da 1.581. Con 4 candidatos, τ = 5.012",
            "     y sale P12.",
            "3) Hijo 3: P08 = 5.532 (no entra), P13 = 3.046 (entra;",
            "     sale P01). τ = 3.689. P03: cota |3.046 − 6.796| = 3.749",
            "     > τ ⇒ se descarta sin calcular d(Q,P03).",
            "4) Hijo 2: P10 = 4.118 (no entra), P14 = 3.225 (entra;",
            "     sale P05). τ = 3.225. P06: cota 4.026 > τ ⇒ descartado.",
            "5) Hijo 1: cota 3.356 > τ = 3.225 ⇒ se poda la rama.",
            "",
            "Cota de un punto: max |d(Q,vp) − d(p,vp)| sobre los VP",
            "conocidos (Sv1, Sv2 de la hoja y PATH); si supera τ, no",
            "puede entrar al top-k.",
        ]
        if axt is not None:
            _panel_texto(axt, "Lectura de la traza (k-NN con branch-and-bound)", lineas, color_titulo=ORANGE)
    asas = [Patch(facecolor=REGION_COLORS[0], edgecolor="#9CA3AF", label="Hijo 0"),
            Patch(facecolor="#D1D5DB", edgecolor="#9CA3AF", label="Hijo 1 (podado)"),
            Patch(facecolor=REGION_COLORS[2], edgecolor="#9CA3AF", label="Hijo 2"),
            Patch(facecolor=REGION_COLORS[3], edgecolor="#9CA3AF", label="Hijo 3")]
    asas += _leyenda_marcadores()
    ax.legend(handles=asas, loc="upper center", bbox_to_anchor=(0.5, -0.105), ncol=4, fontsize=8.0,
              handlelength=1.4, columnspacing=1.0)
    nombre = nombre or ("fig_toy_rango.png" if tipo == "rango" else "fig_toy_knn.png")
    return _guardar(fig, nombre, dpi=190, carpeta=carpeta)


def fig_toy_rango(toy_arbol: dict, toy_res: dict, **kw) -> str:
    return _fig_toy_consulta(toy_arbol, toy_res, "rango", **kw)


def fig_toy_knn(toy_arbol: dict, toy_res: dict, **kw) -> str:
    return _fig_toy_consulta(toy_arbol, toy_res, "knn", **kw)


def fig_axiomas(res: dict) -> str:
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    for nombre, (x, y) in COORDS.items():
        if nombre in ("P01", "P02", "P09"):
            continue
        ax.scatter([x], [y], s=42, facecolors="#D1D5DB", edgecolors="white", zorder=3)
        ax.annotate(nombre, (x, y), xytext=(6, 3), textcoords="offset points", fontsize=8.0, color=GRAY)
    tri = ["P01", "P02", "P09"]
    pos = {n: COORDS[n] for n in tri}
    pos_texto = {"P01P02": (2.75, 1.62, "center"), "P02P09": (3.95, 5.60, "left"),
                 "P01P09": (1.15, 6.30, "left")}
    for a, b, col in [("P01", "P02", BLUE), ("P02", "P09", TEAL), ("P01", "P09", ORANGE)]:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        ax.plot([x1, x2], [y1, y2], color=col, lw=2.2, zorder=4)
        d = float(np.hypot(x2 - x1, y2 - y1))
        tx, ty, ha = pos_texto[a + b]
        ax.text(tx, ty, f"d({a},{b}) = {d:.3f}", fontsize=9.6, fontweight="bold", color=col,
                ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.88), zorder=6)
    for n, (x, y) in pos.items():
        ax.scatter([x], [y], s=150, facecolors=NAVY, edgecolors="white", lw=1.5, zorder=7)
        ax.annotate(n, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=10, fontweight="bold")
    d12 = float(np.hypot(COORDS["P01"][0] - COORDS["P02"][0], COORDS["P01"][1] - COORDS["P02"][1]))
    d29 = float(np.hypot(COORDS["P02"][0] - COORDS["P09"][0], COORDS["P02"][1] - COORDS["P09"][1]))
    d19 = float(np.hypot(COORDS["P01"][0] - COORDS["P09"][0], COORDS["P01"][1] - COORDS["P09"][1]))
    axises = [f"• No negatividad: d(x, y) ≥ 0",
              f"• Identidad: d(x, y) = 0 ⇔ x = y",
              f"• Simetría: d(x, y) = d(y, x)",
              f"• Desigualdad triangular: d(x, z) ≤ d(x, y) + d(y, z)"]
    ax.text(0.985, 0.975, "\n".join(axises), transform=ax.transAxes, ha="right", va="top", fontsize=9.4,
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#D1D5DB", lw=0.8))
    fig.text(0.5, -0.015,
             f"Ejemplo con el triángulo P01–P02–P09:\n"
             f"d(P01,P09) = {d19:.3f} ≤ d(P01,P02) + d(P02,P09) = {d12:.3f} + {d29:.3f} = {d12 + d29:.3f}  ✓",
             ha="center", va="top", fontsize=9.4, fontweight="bold", color=NAVY, linespacing=1.35,
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFF7ED", edgecolor="#FDBA74", lw=0.8))
    ax.set_title("Fase 1 · El MVPT solo necesita una distancia métrica: los 4 axiomas", pad=10)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_aspect("equal")
    ax.set_xlim(-0.3, 12.0); ax.set_ylim(1.0, 11.2)
    return _guardar(fig, "fig_axiomas.png")


def fig_verificacion(res: dict) -> str:
    val = res["validacion"]
    nombres = [v["conjunto"].replace(" (Levenshtein)", "\n(Levenshtein)").replace(" (real, 64D)", "\n(real, 64D)")
               for v in val]
    rango = [v["comparaciones_rango"] for v in val]
    knn = [v["comparaciones_knn"] for v in val]
    fallos = [v["fallos_rango"] + v["fallos_knn"] + v["errores_estructura"] for v in val]
    y = np.arange(len(val))
    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    b1 = ax.barh(y, rango, color=BLUE, label="comparaciones por rango", height=0.55)
    b2 = ax.barh(y, knn, left=rango, color=TEAL, label="comparaciones k-NN", height=0.55)
    for i in range(len(val)):
        total = rango[i] + knn[i]
        ax.text(total + 15, y[i], f"{total:,} comparaciones · {fallos[i]} fallos".replace(",", " "),
                va="center", fontsize=10.0, fontweight="bold", color=GREEN)
        ax.text(rango[i] / 2, y[i], f"{rango[i]}", ha="center", va="center", fontsize=8.8, color="white")
        ax.text(rango[i] + knn[i] / 2, y[i], f"{knn[i]}", ha="center", va="center", fontsize=8.8, color="white")
    ax.set_yticks(y); ax.set_yticklabels(nombres, fontsize=9.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 2050)
    ax.set_xlabel("Número de comparaciones exactas MVPT vs fuerza bruta")
    ax.set_title("Fase 5 · Validación exhaustiva: todos los resultados coinciden con la fuerza bruta", pad=10)
    ax.legend(loc="lower right", ncol=1)
    ax.grid(axis="y", visible=False)
    return _guardar(fig, "fig_verificacion.png")


def fig_construccion(res: dict) -> str:
    arb = pd.DataFrame(res["arboles"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0]})
    nombres = ["Toy 2D", "Dígitos 8×8", "Sintético 2D", "Códigos (edit.)"]
    etq = []
    for nombre in arb["conjunto"]:
        if "Toy" in nombre: etq.append("Toy 2D\nn = 15")
        elif "Dígitos" in nombre: etq.append("Dígitos 8×8\nn = 1 600")
        elif "Sintético" in nombre: etq.append("Sintético 2D\nn = 1 900")
        else: etq.append("Códigos\nn = 400")
    vpi = arb["vps_internos"].to_numpy() / arb["n"].to_numpy() * 100
    vph = arb["vps_hoja"].to_numpy() / arb["n"].to_numpy() * 100
    reg = arb["puntos_regulares_hoja"].to_numpy() / arb["n"].to_numpy() * 100
    x = np.arange(len(arb))
    ax1.bar(x, vpi, color=NAVY, label="VP internos (2 por nodo interno)", width=0.6)
    ax1.bar(x, vph, bottom=vpi, color=BLUE, label="VP de hoja", width=0.6)
    ax1.bar(x, reg, bottom=vpi + vph, color=TEAL, label="puntos regulares de hoja", width=0.6)
    for i in range(len(arb)):
        ax1.text(x[i], vpi[i] / 2, f"{int(arb['vps_internos'][i])}", ha="center", va="center", color="white", fontsize=8.8)
        ax1.text(x[i], vpi[i] + vph[i] / 2, f"{int(arb['vps_hoja'][i])}", ha="center", va="center", color="white", fontsize=8.8)
        ax1.text(x[i], vpi[i] + vph[i] + reg[i] / 2, f"{int(arb['puntos_regulares_hoja'][i])}", ha="center", va="center",
                 color="white", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(etq, fontsize=9.0)
    ax1.set_ylim(0, 108); ax1.set_ylabel("% de los n puntos almacenados")
    ax1.set_title("Cada punto se guarda una sola vez (por rol)", fontsize=11.2)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8.6)
    ax1.grid(axis="x", visible=False)
    ratio = arb["dist_construccion"].to_numpy() / arb["n"].to_numpy()
    colores = [BLUE, NAVY, TEAL, ORANGE]
    ax2.bar(x, ratio, color=colores, width=0.6)
    for i in range(len(arb)):
        total = f"{int(arb['dist_construccion'][i]):,}".replace(",", " ")
        ax2.text(x[i], ratio[i] + 0.25, f"{ratio[i]:.2f}·n\n({total})", ha="center",
                 va="bottom", fontsize=8.8, color=DARK)
    ax2.set_xticks(x); ax2.set_xticklabels(["Toy", "Dígitos", "Sintético", "Códigos"], fontsize=9.2)
    ax2.set_ylim(0, max(ratio) * 1.35); ax2.set_ylabel("distancias de construcción / n")
    ax2.set_title("Construcción: costo cercano a n·log n", fontsize=11.2)
    ax2.grid(axis="x", visible=False)
    return _guardar(fig, "fig_construccion.png")


def fig_arbol_digitos() -> str:
    d = datos.preparar_digitos()
    t = MVPT(d["X_idx"], euclidiana, k=cfg.MVPT_K, p=cfg.MVPT_P, ids=d["ids"])
    root = t.raiz

    def info_subarbol(nd) -> tuple[int, int]:
        if nd.es_hoja:
            return 1, 1
        hojas, altura = 0, 0
        for h in nd.hijos:
            if h is not None:
                hh, aa = info_subarbol(h)
                hojas += hh; altura = max(altura, aa)
        return hojas, altura + 1

    fig, ax = plt.subplots(figsize=(13.6, 6.6))
    ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 100)

    def caja(x, y, w, h, fc, ec):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.3,rounding_size=1.0",
                                    facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=2))

    caja(50, 83, 58, 21, "#EEF3FA", NAVY)
    ax.text(50, 91.5, "Nodo interno 0 (raíz) · n = 1 600 · altura total = 5 · 256 hojas", ha="center", va="center",
            fontsize=12.3, fontweight="bold", color=NAVY)
    ax.text(50, 84.2, f"Sv1 = {t.ids[root.sv1]} (M1 = {root.m1:.2f})  ·  Sv2 = {t.ids[root.sv2]} "
                      f"(M2[1] = {root.m2[0]:.2f}; M2[2] = {root.m2[1]:.2f})",
            ha="center", va="center", fontsize=9.2)
    ax.text(50, 77.6, "Cada hijo se subdivide recursivamente hasta que |S| ≤ k + 2 = 10 (k = 8, p = 2)",
            ha="center", va="center", fontsize=9.2, color=GRAY)
    xs = [13.0, 37.5, 62.5, 87.0]
    nombres = ["cerca / cerca (hijo 0)", "cerca / lejos (hijo 1)", "lejos / cerca (hijo 2)", "lejos / lejos (hijo 3)"]
    colores = [BLUE, ORANGE, TEAL, RED]
    for c, h in enumerate(root.hijos):
        x = xs[c]
        ax.annotate("", xy=(x, 48.5), xytext=(50, 72.0),
                    arrowprops=dict(arrowstyle="-|>", color="#9CA3AF", lw=1.4), zorder=1)
        ax.text((50 + x) / 2 + (-3.0 if c < 2 else 3.0), 61.0, nombres[c], ha="center", va="center",
                fontsize=8.9, color=GRAY, rotation=24 if c < 2 else -24)
        hojas, altura = info_subarbol(h)
        caja(x, 30, 22.8, 32, "#F8FAFC", colores[c])
        ax.add_patch(Rectangle((x - 11.4, 42.5), 22.8, 3.7, facecolor=colores[c], edgecolor="none", zorder=3))
        ax.text(x, 44.35, f"Hijo {c} · nodo {h.id} · n = {h.tamano}", ha="center", va="center", fontsize=9.8,
                fontweight="bold", color="white", zorder=4)
        lineas = [f"Sv1 = {t.ids[h.sv1]}", f"Sv2 = {t.ids[h.sv2]}",
                  f"M1 = {h.m1:.2f}", f"M2 = ({h.m2[0]:.2f}, {h.m2[1]:.2f})",
                  f"subárbol: {hojas} hojas, altura {altura}"]
        ax.text(x, 29.0, "\n".join(lineas), ha="center", va="center", fontsize=9.0, linespacing=1.6, color=DARK)
    ax.text(50, 4.5, "MVPT real sobre dígitos 8×8 (64D): 85 nodos internos, 256 hojas, 2 VP por nodo y 6 umbrales por nodo interno; "
                     "construcción con 14 529 distancias.",
            ha="center", va="center", fontsize=9.4, color=GRAY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#D1D5DB", lw=0.8))
    return _guardar(fig, "fig_arbol_digitos.png", dpi=190)


CLAVES_BENCH = ["digitos", "sintetico2d", "cadenas"]
TITULOS_BENCH = {"digitos": "Dígitos 8×8 (real, 64D) · n = 1 600",
                 "sintetico2d": "Sintético 2D agrupado · n = 1 900",
                 "cadenas": "Códigos textuales (Levenshtein) · n = 400"}


def _etiqueta_corta(etq: str) -> str:
    return etq.replace("r = ", "r=").replace(" %", " %")


def _panel_distancias(res: dict) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.9))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.09, hspace=0.46, wspace=0.20)
    for col, clave in enumerate(CLAVES_BENCH):
        b = res["bench"][clave]
        n = b["n_indice"]
        for fila, tipo, color in [(0, "rango", BLUE), (1, "knn", TEAL)]:
            ax = axes[fila, col]
            filas = b[tipo]
            x = np.arange(len(filas))
            pct = [f["dist_mvpt"] / n * 100 for f in filas]
            ax.bar(x, pct, color=color, width=0.66, zorder=3)
            ax.axhline(100, color=RED, ls="--", lw=1.3, zorder=4)
            for i, f in enumerate(filas):
                etiqueta_red = f"−{f['reduccion_pct']:.0f} %"
                if pct[i] >= 80:
                    ax.text(x[i], pct[i] - 3.5, etiqueta_red, ha="center", va="top",
                            fontsize=8.6, fontweight="bold", color="white")
                    ax.text(x[i], pct[i] / 2 + 4, f"{int(round(f['dist_mvpt']))}", ha="center", va="center",
                            fontsize=8.6, color="white", fontweight="bold")
                else:
                    ax.text(x[i], pct[i] + 3.5, etiqueta_red, ha="center", va="bottom",
                            fontsize=8.6, fontweight="bold", color=color)
                    if pct[i] >= 18:
                        ax.text(x[i], pct[i] / 2, f"{int(round(f['dist_mvpt']))}", ha="center", va="center",
                                fontsize=8.6, color="white", fontweight="bold")
                    else:
                        ax.text(x[i], pct[i] + 9.5, f"{int(round(f['dist_mvpt']))}", ha="center", va="bottom",
                                fontsize=8.2, color=color, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([_etiqueta_corta(f["etiqueta"]) for f in filas], fontsize=8.9)
            ax.set_ylim(0, 118)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_yticklabels(["0", "25", "50", "75", "100 %"])
            ax.grid(axis="x", visible=False)
            if fila == 0:
                ax.set_title(TITULOS_BENCH[clave], fontsize=10.8, pad=8)
            if col == 0:
                ax.set_ylabel("rango (Q, r)\n% de n distancias" if fila == 0 else "k-NN\n% de n distancias",
                              fontsize=9.8, fontweight="bold", color=NAVY)
            if fila == 0:
                ax.text(0.5, 103, "fuerza bruta = 100 %", transform=ax.get_yaxis_transform(),
                        ha="center", va="bottom", fontsize=8.2, color=RED)
    fig.suptitle("Fase 6 · Distancias calculadas por consulta: MVPT (barras) frente a fuerza bruta (línea roja = n)",
                 fontsize=13.2, fontweight="bold", color=NAVY, y=0.975)
    fig.text(0.5, 0.012, "Radios de rango definidos por cuantiles de la distancia de cada consulta (1 %, 5 %, 10 %, 20 %); "
                         "en códigos, radios enteros r = 1..4. Cada barra resume 60 (dígitos), 100 (2D) o 40 (códigos) consultas.",
             ha="center", va="center", fontsize=8.8, color=GRAY)
    return _guardar(fig, "fig_bench_distancias.png", dpi=185)


def _panel_tiempo(res: dict) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.9))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.11, hspace=0.46, wspace=0.20)
    for col, clave in enumerate(CLAVES_BENCH):
        b = res["bench"][clave]
        for fila, tipo in [(0, "rango"), (1, "knn")]:
            ax = axes[fila, col]
            filas = b[tipo]
            x = np.arange(len(filas))
            vals = [f["speedup"] for f in filas]
            ax.set_yscale("log")
            ax.axhline(1.0, color=RED, ls="--", lw=1.3, zorder=2)
            ax.axhspan(1.0, 70, color="#ECFDF3", zorder=0)
            for i, f in enumerate(filas):
                v = f["speedup"]
                color = GREEN if v >= 1.0 else ORANGE
                ax.plot([x[i], x[i]], [1.0, v], color=color, lw=2.0, zorder=3)
                ax.scatter([x[i]], [v], s=62, color=color, edgecolors="white", lw=1.0, zorder=4)
                if i == 0:
                    ax.annotate(f"{v:.2f}×", (x[i], v), xytext=(13, 8 if v >= 1.0 else -16),
                                textcoords="offset points", ha="left", fontsize=9.0, fontweight="bold", color=color)
                else:
                    ax.annotate(f"{v:.2f}×", (x[i], v), xytext=(0, 8 if v >= 1.0 else -16),
                                textcoords="offset points", ha="center", fontsize=9.0, fontweight="bold", color=color)
            ax.set_xticks(x)
            ax.set_xticklabels([_etiqueta_corta(f["etiqueta"]) for f in filas], fontsize=8.9)
            ax.set_ylim(0.5, 70)
            ax.set_yticks([0.5, 0.75, 1, 1.5, 2, 3, 5, 10, 20, 30, 50])
            ax.set_yticklabels(["0.5×", "0.75×", "1×", "1.5×", "2×", "3×", "5×", "10×", "20×", "30×", "50×"],
                               fontsize=8.4)
            ax.minorticks_off()
            ax.grid(axis="x", visible=False)
            if fila == 0:
                ax.set_title(TITULOS_BENCH[clave], fontsize=10.8, pad=8)
                ax.text(0.99, 0.94, "MVPT más rápido", transform=ax.transAxes, ha="right", va="top",
                        fontsize=8.0, color=GREEN)
                ax.text(0.02, 0.04, "MVPT más lento", transform=ax.transAxes, ha="left", va="bottom",
                        fontsize=8.0, color=ORANGE)
            if col == 0:
                ax.set_ylabel("rango (Q, r)\naceleración" if fila == 0 else "k-NN\naceleración",
                              fontsize=9.8, fontweight="bold", color=NAVY)
    fig.suptitle("Fase 6 · Tiempo de consulta: aceleración = tiempo de fuerza bruta / tiempo del MVPT (escala logarítmica)",
                 fontsize=13.2, fontweight="bold", color=NAVY, y=0.975)
    fig.text(0.5, 0.012, "Tiempo de pared mínimo de 5 repeticiones por consulta (con calentamiento), promediado sobre las consultas. "
                         "Un valor > 1× significa que el MVPT responde más rápido que el barrido lineal.",
             ha="center", va="center", fontsize=8.8, color=GRAY)
    return _guardar(fig, "fig_bench_tiempo.png", dpi=185)


def fig_bench_distancias(res: dict) -> str:
    return _panel_distancias(res)


def fig_bench_tiempo(res: dict) -> str:
    return _panel_tiempo(res)


def fig_sensibilidad(res: dict) -> str:
    sens = res["sensibilidad"]
    dk = pd.DataFrame(sens["k"]); dp = pd.DataFrame(sens["p"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7))
    x = np.arange(len(dk))
    ax1.plot(x, dk["dist_mvpt"], color=NAVY, lw=2.0, marker="o", ms=7, zorder=3)
    for i, row in dk.iterrows():
        ax1.annotate(f"{row['dist_mvpt']:.0f}\nh={int(row['altura'])}, {int(row['hojas'])} hojas",
                     (i, row["dist_mvpt"]), xytext=(0, 12), textcoords="offset points", ha="center",
                     fontsize=8.4, color=DARK,
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88))
    ax1.set_xticks(x); ax1.set_xticklabels([f"k = {int(v)}" for v in dk["k"]], fontsize=9.2)
    ax1.set_ylim(dk["dist_mvpt"].min() * 0.86, dk["dist_mvpt"].max() * 1.16)
    ax1.set_ylabel("distancias medias por consulta k-NN (k = 10)")
    ax1.set_title("Efecto de la capacidad de hoja k (dígitos, p = 2)", fontsize=11.3)
    ax1.grid(axis="x", visible=False)
    x2 = np.arange(len(dp))
    ax2.bar(x2 - 0.18, dp["distancias_precomputadas"], width=0.36, color="#BFDBFE", label="distancias precomputadas en hojas")
    ax2.set_ylabel("distancias precomputadas (nº)", color=BLUE)
    ax2.set_ylim(0, dp["distancias_precomputadas"].max() * 1.25)
    ax2b = ax2.twinx()
    ax2b.plot(x2 + 0.18, dp["dist_mvpt"], color=TEAL, lw=2.0, marker="s", ms=6.5, label="distancias por consulta k-NN")
    for i, v in enumerate(dp["dist_mvpt"]):
        ax2b.annotate(f"{v:.0f}", (i + 0.18, v), xytext=(0, 8), textcoords="offset points", ha="center",
                      fontsize=8.6, fontweight="bold", color=TEAL)
    ax2b.set_ylabel("distancias medias por consulta k-NN (k = 10)", color=TEAL)
    ax2b.set_ylim(dp["dist_mvpt"].min() * 0.93, dp["dist_mvpt"].max() * 1.05)
    ax2b.grid(False); ax2b.spines["right"].set_visible(True); ax2b.spines["right"].set_color(TEAL)
    ax2.set_xticks(x2); ax2.set_xticklabels([f"p = {int(v)}" for v in dp["p"]], fontsize=9.2)
    ax2.set_title("Efecto de p (distancias precomputadas; k = 8)", fontsize=11.3)
    ax2.grid(axis="x", visible=False)
    asas = [Patch(facecolor="#BFDBFE", label="distancias precomputadas (eje izq.)"),
            Line2D([0], [0], color=TEAL, lw=2, marker="s", label="distancias por consulta (eje der.)")]
    ax2.legend(handles=asas, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8.6)
    fig.suptitle("Fase 6 · Sensibilidad a los parámetros del MVPT (dígitos 8×8 reales, 40 consultas)",
                 fontsize=12.6, fontweight="bold", color=NAVY, y=1.015)
    fig.text(0.5, -0.085, "La fuerza bruta calcularía 1 600 distancias por consulta: todas las configuraciones quedan por debajo. "
                          "Más p reduce distancias de consulta pero aumenta las precomputadas.",
             ha="center", va="top", fontsize=8.8, color=GRAY)
    return _guardar(fig, "fig_sensibilidad.png")


def fig_dimensionalidad(res: dict) -> str:
    dim = pd.DataFrame(res["dimensionalidad"])
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5))
    est = {"uniforme": (NAVY, "-", "o"), "agrupada": (TEAL, "--", "s")}
    for clave, (col, ls, mk) in est.items():
        g = dim[dim["distribucion"] == clave].sort_values("d")
        x = np.arange(len(g))
        axes[0].plot(x, g["knn_ratio"] * 100, color=col, ls=ls, marker=mk, lw=2.0, ms=6, label=clave)
        axes[1].plot(x, g["rango_ratio"] * 100, color=col, ls=ls, marker=mk, lw=2.0, ms=6, label=clave)
        axes[2].plot(x, g["contraste_relativo"], color=col, ls=ls, marker=mk, lw=2.0, ms=6, label=clave)
        axes[2].set_yscale("log")
    ds = sorted(dim["d"].unique())
    for ax in axes:
        ax.set_xticks(np.arange(len(ds))); ax.set_xticklabels([str(d) for d in ds])
        ax.set_xlabel("dimensión d (n = 1 200, escala log₂ en los datos)")
        ax.grid(axis="x", visible=False)
    axes[0].axhline(100, color=RED, ls="--", lw=1.0)
    axes[1].axhline(100, color=RED, ls="--", lw=1.0)
    axes[0].set_ylim(0, 108); axes[1].set_ylim(0, 108)
    axes[0].set_ylabel("% de n distancias (k-NN, k = 5)")
    axes[1].set_ylabel("% de n distancias (rango, 5 % de selectividad)")
    axes[2].set_ylabel("contraste relativo medio: (d_max − d_min) / d_min")
    axes[0].set_title("k-NN: la poda desaparece al crecer d", fontsize=11.2)
    axes[1].set_title("Rango: misma tendencia", fontsize=11.2)
    axes[2].set_title("Las distancias se concentran", fontsize=11.2)
    axes[0].legend(title="distribución", loc="upper left")
    axes[0].text(0.97, 0.71, "sin poda\n(= fuerza bruta)", transform=axes[0].transAxes, ha="right",
                 va="top", fontsize=8.5, color=RED)
    fig.suptitle("Fase 6 · Maldición de la dimensionalidad: con n fijo, más dimensiones reducen las cotas útiles",
                 fontsize=12.6, fontweight="bold", color=NAVY, y=1.02)
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.32, bottom=0.14, top=0.86)
    return _guardar(fig, "fig_dimensionalidad.png")


def fig_escalabilidad(res: dict) -> str:
    esc = pd.DataFrame(res["escalabilidad"]).sort_values("n")
    n = esc["n"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.2))
    fig.subplots_adjust(left=0.08, right=0.975, top=0.88, bottom=0.09, hspace=0.42, wspace=0.24)
    ax = axes[0, 0]
    ax.plot(n, esc["dist_construccion"] / n, color=NAVY, lw=2.0, marker="o", ms=6)
    for xi, yi in zip(n, esc["dist_construccion"] / n):
        ax.annotate(f"{yi:.1f}", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.6, color=NAVY)
    ax.set_xscale("log"); ax.set_xticks(n); ax.set_xticklabels([f"{int(v):,}".replace(",", " ") for v in n], fontsize=8.6)
    ax.minorticks_off(); ax.set_ylim(0, 14)
    ax.set_xlabel("n (escala log)"); ax.set_ylabel("distancias de construcción / n")
    ax.set_title("(a) Construcción: costo por punto ~ log n", fontsize=11.0)
    ax = axes[0, 1]
    ax.plot(n, esc["t_construccion_ms"], color=NAVY, lw=2.0, marker="o", ms=6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(n)
    ax.set_xticklabels([f"{int(v):,}".replace(",", " ") for v in n], fontsize=8.6); ax.minorticks_off()
    for xi, yi in zip(n, esc["t_construccion_ms"]):
        ax.annotate(f"{yi:.1f} ms", (xi, yi), xytext=(-7, 7), textcoords="offset points", ha="right",
                    fontsize=8.4, color=DARK)
    ax.set_xlabel("n (escala log)"); ax.set_ylabel("tiempo de construcción (ms, log)")
    ax.set_title("(b) Tiempo de construcción del MVPT", fontsize=11.0)
    ax = axes[1, 0]
    ax.plot(n, esc["knn_t_bf_ms"], color=RED, lw=2.0, marker="s", ms=6, label="fuerza bruta (barrido lineal)")
    ax.plot(n, esc["knn_t_mvpt_ms"], color=TEAL, lw=2.0, marker="o", ms=6, label="MVPT")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(n)
    ax.set_xticklabels([f"{int(v):,}".replace(",", " ") for v in n], fontsize=8.6); ax.minorticks_off()
    ax.set_xlabel("n (escala log)"); ax.set_ylabel("tiempo medio por consulta k-NN k = 5 (ms, log)")
    ax.set_title("(c) Tiempo k-NN: el barrido lineal crece como n", fontsize=11.0)
    ax.annotate(f"{esc['knn_speedup'].iloc[-1]:.1f}× más rápido\nen n = 8 000", (n[-1], esc["knn_t_mvpt_ms"].iloc[-1]),
                xytext=(-118, 24), textcoords="offset points", fontsize=8.8, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2))
    ax.legend(loc="upper left", fontsize=8.8)
    ax = axes[1, 1]
    ax.plot(n, n, color=RED, lw=2.0, marker="s", ms=6, label="fuerza bruta: n distancias")
    ax.plot(n, esc["knn_dist_mvpt"], color=TEAL, lw=2.0, marker="o", ms=6, label="MVPT: distancias por consulta")
    ax.set_xscale("log"); ax.set_xticks(n)
    ax.set_xticklabels([f"{int(v):,}".replace(",", " ") for v in n], fontsize=8.6); ax.minorticks_off()
    ax.set_xlabel("n (escala log)"); ax.set_ylabel("distancias por consulta k-NN (k = 5)")
    ax.set_title("(d) Distancias k-NN: el MVPT casi no crece con n", fontsize=11.0)
    for xi, yi in zip(n, esc["knn_dist_mvpt"]):
        ax.annotate(f"{yi:.0f}", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.4, color=TEAL)
    ax.legend(loc="upper left", fontsize=8.8)
    fig.suptitle("Fase 6 · Escalabilidad con n (d = 4, datos agrupados, 30 consultas por tamaño)",
                 fontsize=12.8, fontweight="bold", color=NAVY, y=0.965)
    return _guardar(fig, "fig_escalabilidad.png")


def fig_resumen_rendimiento(res: dict) -> str:
    claves = ["digitos", "sintetico2d", "cadenas"]
    nombres = ["Dígitos 8×8\n(real, 64D)", "Sintético 2D\nagrupado", "Códigos textuales\n(Levenshtein)"]
    red_r, red_k, sp_r, sp_k = [], [], [], []
    for c in claves:
        b = res["bench"][c]
        fr = b["rango"][1]
        fk = b["knn"][1]
        red_r.append(fr["reduccion_pct"]); red_k.append(fk["reduccion_pct"])
        sp_r.append(fr["speedup"]); sp_k.append(fk["speedup"])
    x = np.arange(3); w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    ax1.bar(x - w / 2, red_r, w, color=BLUE, label="rango (5 % de selectividad; r = 2)")
    ax1.bar(x + w / 2, red_k, w, color=TEAL, label="k-NN (k = 5)")
    for i in range(3):
        ax1.text(x[i] - w / 2, red_r[i] + 1.6, f"{red_r[i]:.0f} %", ha="center", fontsize=9.0, fontweight="bold", color=BLUE)
        ax1.text(x[i] + w / 2, red_k[i] + 1.6, f"{red_k[i]:.0f} %", ha="center", fontsize=9.0, fontweight="bold", color=TEAL)
    ax1.set_ylim(0, 112); ax1.set_ylabel("% menos distancias que la fuerza bruta")
    ax1.set_xticks(x); ax1.set_xticklabels(nombres, fontsize=9.2)
    ax1.set_title("Poda: reducción de distancias", fontsize=11.3)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8.6)
    ax1.grid(axis="x", visible=False)
    ax2.axhline(1.0, color=RED, ls="--", lw=1.2)
    ax2.bar(x - w / 2, sp_r, w, color=BLUE, label="rango (5 % de selectividad; r = 2)")
    ax2.bar(x + w / 2, sp_k, w, color=TEAL, label="k-NN (k = 5)")
    for i in range(3):
        ax2.text(x[i] - w / 2, sp_r[i] + 0.35, f"{sp_r[i]:.2f}×", ha="center", fontsize=9.0, fontweight="bold", color=BLUE)
        ax2.text(x[i] + w / 2, sp_k[i] + 0.35, f"{sp_k[i]:.2f}×", ha="center", fontsize=9.0, fontweight="bold", color=TEAL)
    ax2.set_ylim(0, max(sp_r + sp_k) * 1.25); ax2.set_ylabel("aceleración en tiempo (fuerza bruta / MVPT)")
    ax2.set_xticks(x); ax2.set_xticklabels(nombres, fontsize=9.2)
    ax2.set_title("Tiempo: aceleración (1× = empate)", fontsize=11.3)
    ax2.grid(axis="x", visible=False)
    fig.suptitle("Fase 6 · Resumen del rendimiento del MVPT frente a la fuerza bruta", fontsize=12.8,
                 fontweight="bold", color=NAVY, y=1.02)
    fig.subplots_adjust(left=0.07, right=0.985, wspace=0.22, bottom=0.24, top=0.84)
    return _guardar(fig, "fig_resumen_rendimiento.png")


def generar_todas(verbose: bool = True) -> list[str]:
    res = cargar_json(cfg.RES_DIR / "resumen.json")
    toy_arbol = cargar_json(cfg.RES_DIR / "toy_arbol.json")
    toy_res = cargar_json(cfg.RES_DIR / "toy_resultados.json")
    tareas = [
        ("toy espacio", lambda: fig_toy_espacio(res)),
        ("toy partición", lambda: fig_toy_particion(toy_arbol)),
        ("toy árbol", lambda: fig_toy_arbol(toy_arbol)),
        ("toy rango", lambda: fig_toy_rango(toy_arbol, toy_res)),
        ("toy k-NN", lambda: fig_toy_knn(toy_arbol, toy_res)),
        ("axiomas", lambda: fig_axiomas(res)),
        ("verificación", lambda: fig_verificacion(res)),
        ("construcción", lambda: fig_construccion(res)),
        ("árbol dígitos", lambda: fig_arbol_digitos()),
        ("bench distancias", lambda: fig_bench_distancias(res)),
        ("bench tiempo", lambda: fig_bench_tiempo(res)),
        ("sensibilidad", lambda: fig_sensibilidad(res)),
        ("dimensionalidad", lambda: fig_dimensionalidad(res)),
        ("escalabilidad", lambda: fig_escalabilidad(res)),
        ("resumen rendimiento", lambda: fig_resumen_rendimiento(res)),
    ]
    rutas = []
    for nombre, fn in tareas:
        ruta = fn()
        rutas.append(ruta)
        if verbose:
            print(f"  [fig] {nombre:20s} -> {Path(ruta).name}")
    return rutas


if __name__ == "__main__":
    generar_todas()
