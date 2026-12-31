from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_T0 = time.perf_counter()


def _log(msg: str) -> None:
    print(f"[{time.perf_counter() - _T0:6.1f} s] {msg}", flush=True)


def etapa_pruebas() -> bool:
    from src import pruebas

    res = pruebas.resumen_pruebas()
    ok = bool(res.get("ok"))
    estado = "OK" if ok else "CON FALLOS"
    print(f"[pruebas] {res['pruebas_ejecutadas']} pruebas, {res['fallos']} fallos, "
          f"{res['errores']} errores -> {estado}", flush=True)
    return ok


def etapa_analisis() -> None:
    from src import experimentos

    _log("[análisis] inicio: axiomas, ejemplo, árboles, validación, benchmark, k/p, dimensión y escala")
    res = experimentos.ejecutar_todo(verbose=True)
    val = res.get("validacion", [])
    comp = sum(v.get("comparaciones_rango", 0) + v.get("comparaciones_knn", 0) for v in val)
    fallos = sum(v.get("fallos_rango", 0) + v.get("fallos_knn", 0) for v in val)
    _log(f"[análisis] listo: {comp} comparaciones contra fuerza bruta, "
         f"{fallos} fallos; resumen.json actualizado")


def etapa_figuras() -> None:
    from src import graficos

    rutas = graficos.generar_todas(verbose=False)
    _log(f"[figuras] {len(rutas)} figuras en resultados/figuras/")


def _exigir_resumen() -> bool:
    from src import config as cfg

    if (cfg.RES_DIR / "resumen.json").exists():
        return True
    print("[error] Falta resultados/resumen.json; ejecute primero: main.py --solo-analisis",
          flush=True)
    return False


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(
        description="MultiVantage-Point Tree (MVPT) en espacios métricos: fases 1 a 6")
    p.add_argument("--todo", action="store_true",
                   help="cadena completa: pruebas, fases 1 a 6 y figuras (opción por defecto)")
    p.add_argument("--solo-pruebas", action="store_true",
                   help="solo la suite unittest (21 pruebas)")
    p.add_argument("--solo-analisis", action="store_true",
                   help="solo datos y fases 1 a 6 (resultados/*.csv, *.json)")
    p.add_argument("--solo-figuras", action="store_true",
                   help="solo las figuras de las fases")
    args = p.parse_args(argv)

    if not any(vars(args).values()):
        args.todo = True

    global _T0
    _T0 = time.perf_counter()

    if args.todo:
        _log("Inicio de la cadena completa")
        if not etapa_pruebas():
            print("[error] Hay pruebas fallidas; se detiene antes de generar artefactos.",
                  flush=True)
            return 1
        _log("Etapa 1/3 pruebas OK")
        etapa_analisis()
        _log("Etapa 2/3 análisis OK")
        etapa_figuras()
        _log("Etapa 3/3 figuras OK · cadena completa terminada")
        return 0

    if args.solo_pruebas:
        return 0 if etapa_pruebas() else 1
    if args.solo_analisis:
        etapa_analisis()
        _log("Listo")
        return 0
    if args.solo_figuras:
        if not _exigir_resumen():
            return 1
        etapa_figuras()
        _log("Listo")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
