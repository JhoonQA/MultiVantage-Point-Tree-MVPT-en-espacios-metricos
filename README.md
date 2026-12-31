# MultiVantage-Point Tree (MVPT) en espacios métricos

Implementación desde cero del **MultiVantage-Point
Tree** de Bozkaya y Ozsoyoglu (1999) para consultas por rango y por $k$ vecinos
más cercanos. Solo necesita una función de distancia que cumpla los cuatro
axiomas de métrica; no usa coordenadas ni librerías de indexación.

Cubre las seis fases: fundamentación teórica, estructura e inserción, búsqueda y
poda, análisis de complejidad, implementación funcional y evaluación
experimental.

## Requisitos y ejecución

Dependencias: numpy, pandas, matplotlib y scikit-learn (`requirements.txt`).
Desde la carpeta que contiene `main.py`:

```bash
python -m pip install -r requirements.txt
python main.py
```

| Opción | Acción |
|---|---|
| *(sin opciones)* o `--todo` | Cadena completa: pruebas, fases 1 a 6 y figuras |
| `--solo-pruebas` | Suite unittest (21 pruebas) |
| `--solo-analisis` | Genera `datos/` y ejecuta las fases 1 a 6 en `resultados/` |
| `--solo-figuras` | Regenera las 15 figuras de `resultados/figuras/` |

`--solo-figuras` requiere que exista `resultados/resumen.json`.

## Estructura

```text
.
├── main.py                 Orquestador de las seis fases
├── requirements.txt        Dependencias de Python
├── README.md               Este archivo
├── src/
│   ├── config.py           Rutas, semilla 42, parámetros y paleta
│   ├── util.py             JSON/CSV y formatos
│   ├── metricas.py         Fase 1: L2, L1, L∞, Levenshtein y axiomas
│   ├── mvpt.py             Fase 2: nodos, construcción y validación estructural
│   ├── busqueda.py         Fase 3: rango, kNN, fuerza bruta y contadores
│   ├── datos.py            Conjuntos: ejemplo, dígitos, sintéticos y códigos
│   ├── experimentos.py     Fases 4–6: complejidad, validación, benchmark y barridos
│   ├── pruebas.py          Fase 5: suite unittest (21 pruebas)
│   └── graficos.py         Figuras de las fases
├── datos/                  11 archivos: ejemplo, dígitos, sintético 2D y códigos
└── resultados/             14 CSV, 4 JSON, trazas del ejemplo y figuras/ (15 PNG)
```

## Salidas

- `datos/`: los cuatro conjuntos en CSV y JSON de metadatos.
- `resultados/`: axiomas, construcción, validación, benchmark, sensibilidad,
  dimensionalidad, escalabilidad, trazas del ejemplo y `resultados/resumen.json`.
- `resultados/figuras/`: 15 figuras PNG de las seis fases.

Los resultados son reproducibles con semilla 42 y no usan archivos externos:
los conjuntos se generan o cargan desde `src/datos.py`.

## Resultados principales

| Fase | Resultado |
|---|---|
| 1. Axiomas | 5 configuraciones, 649 pares, 15 510 ternas, 0 violaciones |
| 2. Construcción | Ejemplo: 5 nodos, 41 distancias. Dígitos: 341, 14 529. Sintético 2D: 341, 17 529. Códigos: 85, 2 837. 0 errores estructurales en los 35 árboles |
| 4. Altura y coste | $h = \lceil \log_4((3n+2)/(3k+8)) \rceil + 1$ en 35/35 configuraciones |
| 5. Validación | 21 pruebas; 2 406 comparaciones con fuerza bruta (1 055 rango y 1 351 kNN), 0 fallos; 24/24 escenarios del benchmark con exactitud 100 % |
| 6. Poda | Hasta 99,2 % menos distancias (sintético 2D, kNN $k = 1$); 97,5 % (rango 1 %); 56,9 % (dígitos, kNN $k = 1$); 74,9 % (códigos, rango $r = 1$) |
| 6. Sensibilidad | Mejor $k = 4$ (984,5 distancias medias); $p = 2$ (3 672 distancias precomputadas) |
| 6. Dimensionalidad | Uniforme, kNN: 2,5 % de distancias con $d = 2$, 59,0 % con $d = 8$, 99,1 % con $d = 16$ y 100 % desde $d = 32$ |
| 6. Escalabilidad | Construcción para $n = 250, 500, 1\,000, 2\,000, 4\,000, 8\,000$: 1 637, 3 637, 8 529, 18 529, 42 093 y 90 093 distancias |

Los tiempos dependen del equipo; `resultados/` guarda los valores medidos.
