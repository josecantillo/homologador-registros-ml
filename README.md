# 🔗 homologador-registros-ml

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest-informational)

Motor de **homologación de registros** (*record linkage* / *entity matching*) que asocia registros "sucios" —con abreviaturas, erratas y valores aproximados— contra un **catálogo de referencia** limpio. Usa una **búsqueda progresiva de varios niveles** que va de la coincidencia exacta a la difusa, con un **modelo de Machine Learning** como último recurso.

Es un motor **genérico**: aquí se demuestra homologando un catálogo de productos, pero sirve para conciliar cualquier maestro de datos (proveedores, artículos, clientes, etc.).

## 🧠 Cómo funciona

Para cada registro se prueban estrategias de menor a mayor tolerancia y se detiene en la primera que acierta:

| Nivel | Estrategia |
|------|------------|
| 1 | Exacto: marca + categoría (por jerarquía) + token base + medida |
| 2 | Medida flexible (±tolerancia) |
| 3 | Token base sin restricción de categoría |
| 4 | Similitud difusa (RapidFuzz) dentro de la jerarquía de categorías |
| 5 | Similitud difusa sobre toda la marca |
| 6 | **Predicción con modelo ML** (RandomForest) — opcional |
| 7 | Último recurso: mejor candidato de la marca |

Incluye una **jerarquía de categorías** configurable (p. ej. `LAPTOP_GAMING → LAPTOP → COMPUTO`), **normalización** de texto (tildes, ruido, abreviaturas) y **caché por grupo de características** para no recalcular registros equivalentes.

## 📦 Instalación

```bash
git clone https://github.com/josecantillo/homologador-registros-ml.git
cd homologador-registros-ml
python -m venv .venv
.venv\Scripts\activate        # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
python generar_datos_ejemplo.py     # crea data/ejemplo/ (catálogo + registros sintéticos)
```

## 🚀 Uso

### Línea de comandos

```bash
python -m homologador.cli \
    --catalogo data/ejemplo/catalogo.xlsx \
    --registros data/ejemplo/registros.xlsx \
    --salida salida.xlsx --con-ml
```

### Como librería

```python
import pandas as pd
from homologador import MotorHomologacion

catalogo = pd.read_excel("data/ejemplo/catalogo.xlsx")
motor = MotorHomologacion(catalogo=catalogo, tolerancia_medida=2)

r = motor.homologar({"id_registro": "R1", "marca": "ACME",
                     "categoria": "LAPTOP", "descripcion": "ACME X15 LPT 15", "medida": 15})
print(r.codigo_homologado, r.nivel, r.score)   # CAT-1001 1_exacto 100.0
```

## 📊 Ejemplo de salida

```
Homologados: 30/30
nivel
1_exacto             19
2_medida_flexible     7
3_sin_categoria       4
```

| id_registro | marca | descripcion_input | codigo_homologado | descripcion_catalogo | nivel | estado |
|---|---|---|---|---|---|---|
| REG-0001 | ACME | ACME X15 LPT 15 | CAT-1001 | ACME X15 Laptop 15 | 1_exacto | OK |
| REG-0002 | GLOBEX | GLOBEX Z9 MON 27 | CAT-1007 | GLOBEX Z9 Monitor 27 | 4_fuzzy_categoria | OK |

## 🧪 Datos y pruebas

- `data/ejemplo/` se genera con `generar_datos_ejemplo.py` y es **100 % sintético** (semilla fija, sin datos reales).
- Pruebas: `pip install pytest && pytest -q`.

## 🗂️ Estructura

```
homologador-registros-ml/
├── src/homologador/
│   ├── motor.py            # búsqueda progresiva + caché por grupo
│   ├── normalizacion.py    # limpieza y token base
│   ├── modelo_ml.py        # entrenamiento/uso del clasificador
│   └── cli.py              # orquestador
├── data/ejemplo/           # catálogo + registros sintéticos
├── generar_datos_ejemplo.py
├── tests/test_motor.py
├── pyproject.toml
└── requirements.txt
```

## 📄 Licencia

[MIT](LICENSE) © 2026 José Cantillo
