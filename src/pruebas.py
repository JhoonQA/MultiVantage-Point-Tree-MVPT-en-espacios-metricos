from __future__ import annotations

import math
import sys
import unittest

import numpy as np

from . import config as cfg
from . import datos
from .busqueda import (consulta_knn, consulta_rango, fuerza_bruta_knn,
                       fuerza_bruta_rango, resultados_iguales)
from .metricas import (chebyshev, euclidiana, levenshtein, manhattan,
                       verificar_axiomas)
from .mvpt import MVPT

TOY = datos.preparar_toy()


class TestMetricas(unittest.TestCase):

    def test_euclidiana_conocida(self):
        self.assertAlmostEqual(euclidiana((0, 0), (3, 4)), 5.0)
        self.assertEqual(euclidiana((1, 2, 3), (1, 2, 3)), 0.0)

    def test_manhattan_y_chebyshev(self):
        a, b = (1.0, 2.0, 3.0), (4.0, 0.0, 7.0)
        self.assertAlmostEqual(manhattan(a, b), 3 + 2 + 4)
        self.assertAlmostEqual(chebyshev(a, b), 4.0)

    def test_levenshtein_casos_clasicos(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3.0)
        self.assertEqual(levenshtein("flaw", "lawn"), 2.0)
        self.assertEqual(levenshtein("", "abc"), 3.0)
        self.assertEqual(levenshtein("mismo", "mismo"), 0.0)
        self.assertEqual(levenshtein("abc", "acb"), 2.0)

    def test_axiomas_toy(self):
        for dist in (euclidiana, manhattan, chebyshev):
            r = verificar_axiomas(dist, TOY["X"])
            self.assertTrue(r["cumple"], r)
            self.assertTrue(r["exhaustivo"])
            self.assertEqual(r["n_pares_evaluados"], 105)
            self.assertEqual(r["n_ternas_evaluadas"], 2730)

    def test_axiomas_levenshtein(self):
        palabras = ["kitten", "sitting", "flaw", "lawn", "saturday", "sunday",
                    "gato", "pato", "zorro", "perro"]
        r = verificar_axiomas(levenshtein, palabras)
        self.assertTrue(r["cumple"], r)


class TestConstruccion(unittest.TestCase):

    def test_toy_estructura(self):
        t = MVPT(TOY["X"], euclidiana, k=cfg.TOY_K, p=cfg.TOY_P, ids=TOY["ids"])
        p = t.propiedades()
        self.assertEqual(t.n, 15)
        self.assertEqual(p["nodos_internos"], 1)
        self.assertEqual(p["hojas"], 4)
        self.assertEqual(p["altura"], 2)
        self.assertEqual(p["puntos_almacenados"], 15)
        self.assertEqual(p["vps_internos"], 2)
        self.assertEqual(t.validar_estructura(), [])
        raiz = t.raiz
        self.assertEqual(t.ids[raiz.sv1], "P01")
        self.assertEqual(t.ids[raiz.sv2], "P12")
        self.assertAlmostEqual(raiz.m1, 6.075, places=3)

    def test_tamano_hoja_y_casos_borde(self):
        X = [(float(i), 0.0) for i in range(10)]
        t = MVPT(X, euclidiana, k=8, p=2)
        self.assertTrue(t.raiz.es_hoja)
        self.assertEqual(len(t.raiz.puntos), 8)
        self.assertIsNotNone(t.raiz.sv2)
        self.assertEqual(t.validar_estructura(), [])
        t2 = MVPT(X, euclidiana, k=7, p=2)
        self.assertFalse(t2.raiz.es_hoja)
        self.assertEqual(t2.validar_estructura(), [])
        self.assertEqual(sorted(t2.recolectar_idx(t2.raiz)), list(range(10)))

    def test_un_solo_punto_y_vacio(self):
        t1 = MVPT([(1.5, 2.5)], euclidiana, k=8, p=2)
        self.assertTrue(t1.raiz.es_hoja)
        self.assertIsNone(t1.raiz.sv2)
        self.assertEqual(t1.raiz.puntos, [])
        self.assertEqual(t1.validar_estructura(), [])
        self.assertEqual(consulta_rango(t1, (0, 0), 1.0).resultados, [])
        self.assertEqual(consulta_rango(t1, (0, 0), 3.0).resultados[0][0], 0)
        self.assertEqual(consulta_knn(t1, (0, 0), 5).resultados[0][0], 0)
        t0 = MVPT([], euclidiana, k=8, p=2)
        self.assertEqual(t0.n, 0)
        self.assertIsNone(t0.raiz)
        self.assertEqual(consulta_rango(t0, (0, 0), 1.0).resultados, [])
        self.assertEqual(consulta_knn(t0, (0, 0), 3).resultados, [])
        self.assertEqual(t0.validar_estructura(), [])

    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            MVPT([(0.0, 0.0)], euclidiana, k=0)
        with self.assertRaises(ValueError):
            MVPT([(0.0, 0.0)], euclidiana, p=-1)

    def test_duplicados_y_empates(self):
        rng = np.random.default_rng(5)
        X = rng.integers(0, 3, size=(120, 3)).astype(float)
        X[10:25] = X[0]
        t = MVPT(X, euclidiana, k=4, p=3)
        self.assertEqual(t.validar_estructura(), [])
        self.assertEqual(sorted(t.recolectar_idx(t.raiz)), list(range(120)))
        rng2 = np.random.default_rng(6)
        for _ in range(20):
            q = X[int(rng2.integers(0, 120))]
            for r in (0.0, 1.0, 2.0):
                self.assertTrue(resultados_iguales(consulta_rango(t, q, r),
                                                   fuerza_bruta_rango(t, q, r)))
            for k in (1, 4, 10):
                self.assertTrue(resultados_iguales(consulta_knn(t, q, k),
                                                   fuerza_bruta_knn(t, q, k)))

    def test_todos_identicos(self):
        X = [(2.0, 2.0)] * 20
        t = MVPT(X, euclidiana, k=3, p=2)
        self.assertEqual(t.validar_estructura(), [])
        self.assertEqual(len(consulta_rango(t, (0.0, 0.0), 3.0).resultados), 20)
        r = consulta_knn(t, (0.0, 0.0), 3)
        esperado = math.hypot(2.0, 2.0)
        self.assertEqual([d for _, d in r.resultados], [esperado, esperado, esperado])
        self.assertEqual(r.ids(t), ["x0000", "x0001", "x0002"])


class TestConsultas(unittest.TestCase):

    def setUp(self):
        self.t = MVPT(TOY["X"], euclidiana, k=cfg.TOY_K, p=cfg.TOY_P, ids=TOY["ids"])

    def test_rango_toy(self):
        r = consulta_rango(self.t, TOY["q"], TOY["radio"])
        self.assertEqual(r.ids(self.t), ["P04", "P07"])
        self.assertAlmostEqual(r.distancias()[0], 1.1402, places=3)
        self.assertTrue(resultados_iguales(r, fuerza_bruta_rango(self.t, TOY["q"], TOY["radio"])))
        self.assertEqual(r.stats["dist_calculos"], 9)
        self.assertEqual(r.stats["ramas_podadas"], 1)
        self.assertEqual(r.stats["candidatos"], 2)

    def test_rango_extremos(self):
        self.assertEqual(consulta_rango(self.t, TOY["q"], -0.1).resultados, [])
        self.assertEqual(consulta_rango(self.t, TOY["q"], 0.0).resultados, [])
        todo = consulta_rango(self.t, TOY["q"], 100.0)
        self.assertEqual(len(todo.resultados), 15)
        self.assertTrue(resultados_iguales(todo, fuerza_bruta_rango(self.t, TOY["q"], 100.0)))

    def test_knn_toy(self):
        r = consulta_knn(self.t, TOY["q"], cfg.TOY_KNN_K)
        self.assertEqual(r.ids(self.t), ["P04", "P07", "P13", "P14"])
        self.assertEqual(r.stats["dist_calculos"], 9)
        self.assertEqual(r.stats["ramas_podadas"], 1)
        self.assertTrue(resultados_iguales(r, fuerza_bruta_knn(self.t, TOY["q"], cfg.TOY_KNN_K)))
        for k in range(1, 16):
            self.assertTrue(resultados_iguales(consulta_knn(self.t, TOY["q"], k),
                                               fuerza_bruta_knn(self.t, TOY["q"], k)))

    def test_k_mayor_que_n_y_cero(self):
        self.assertEqual(len(consulta_knn(self.t, TOY["q"], 50).resultados), 15)
        self.assertEqual(consulta_knn(self.t, TOY["q"], 0).resultados, [])

    def test_contador_dist_coincide(self):
        antes = self.t.dist_llamadas
        r = consulta_rango(self.t, TOY["q"], 3.0)
        self.assertEqual(self.t.dist_llamadas - antes, r.stats["dist_calculos"])
        antes = self.t.dist_llamadas
        r = consulta_knn(self.t, TOY["q"], 4)
        self.assertEqual(self.t.dist_llamadas - antes, r.stats["dist_calculos"])

    def test_traza_coherente(self):
        tr: list[dict] = []
        consulta_rango(self.t, TOY["q"], 3.0, traza=tr)
        self.assertTrue(any(e["evento"] == "hijo" and e["podado"] for e in tr))
        self.assertTrue(any(e["evento"] == "punto" and e["descartado"] for e in tr))
        tr2: list[dict] = []
        consulta_knn(self.t, TOY["q"], 4, traza=tr2)
        self.assertTrue(any(e["evento"] == "hijo" and e["podado"] for e in tr2))


class TestAleatorio(unittest.TestCase):

    def _bateria(self, metric, nombre, n_trials=8):
        rng = np.random.default_rng(2024)
        for _ in range(n_trials):
            n = int(rng.integers(2, 140))
            d = int(rng.integers(1, 6))
            X = rng.integers(0, 4, size=(n, d)).astype(float)
            k = int(rng.integers(1, 9))
            p = int(rng.integers(0, 6))
            t = MVPT(X, metric, k=k, p=p)
            self.assertEqual(t.validar_estructura(), [], f"{nombre}: estructura n={n} k={k} p={p}")
            for _ in range(6):
                q = X[int(rng.integers(0, n))]
                r = float(rng.choice([0.0, 0.7, 1.5, 3.0, 10.0]))
                self.assertTrue(resultados_iguales(consulta_rango(t, q, r),
                                                   fuerza_bruta_rango(t, q, r)),
                                f"{nombre}: rango n={n} k={k} p={p} r={r}")
                kk = int(rng.integers(1, min(n, 12) + 1))
                self.assertTrue(resultados_iguales(consulta_knn(t, q, kk),
                                                   fuerza_bruta_knn(t, q, kk)),
                                f"{nombre}: knn n={n} k={k} p={p} kk={kk}")

    def test_euclidiana(self):
        self._bateria(euclidiana, "L2")

    def test_manhattan(self):
        self._bateria(manhattan, "L1")

    def test_chebyshev(self):
        self._bateria(chebyshev, "Linf")

    def test_levenshtein(self):
        rng = np.random.default_rng(77)
        alfabeto = list("abcd")
        palabras = ["".join(rng.choice(alfabeto, size=int(rng.integers(1, 9)))) for _ in range(90)]
        t = MVPT(palabras, levenshtein, k=4, p=3)
        self.assertEqual(t.validar_estructura(), [])
        for _ in range(25):
            q = "".join(rng.choice(alfabeto, size=int(rng.integers(1, 9))))
            for r in (0.0, 1.0, 2.0, 4.0):
                self.assertTrue(resultados_iguales(consulta_rango(t, q, r),
                                                   fuerza_bruta_rango(t, q, r)))
            for kk in (1, 5, 12):
                self.assertTrue(resultados_iguales(consulta_knn(t, q, kk),
                                                   fuerza_bruta_knn(t, q, kk)))


def resumen_pruebas() -> dict:
    modulo = sys.modules[__name__]
    suite = unittest.defaultTestLoader.loadTestsFromModule(modulo)
    resultado = unittest.TextTestRunner(verbosity=1).run(suite)
    return {
        "pruebas_ejecutadas": resultado.testsRun,
        "fallos": len(resultado.failures),
        "errores": len(resultado.errors),
        "ok": resultado.wasSuccessful(),
    }


if __name__ == "__main__":
    unittest.main(verbosity=2)
