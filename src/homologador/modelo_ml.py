"""
Clasificador opcional usado como último nivel de homologación.

Aprende a predecir el `codigo_homologado` a partir de características del
registro (marca, categoría, token base, medida, etc.). Se entrena con el propio
catálogo de referencia como conjunto etiquetado.
"""
from __future__ import annotations

import re

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .normalizacion import descripcion_normalizada, normalizar, token_base

CATEGORICAS = ["marca", "categoria", "tok"]
NUMERICAS = ["medida", "long_desc", "tiene_num"]


def preparar_features(registros) -> pd.DataFrame:
    """Convierte una lista de registros (o DataFrame) en la matriz de features."""
    if isinstance(registros, pd.DataFrame):
        registros = registros.to_dict("records")
    filas = []
    for r in registros:
        desc = r.get("descripcion", "")
        filas.append({
            "marca": normalizar(r.get("marca", "")),
            "categoria": normalizar(r.get("categoria", "")),
            "tok": token_base(desc, r.get("marca", "")),
            "medida": float(r.get("medida", 0) or 0),
            "long_desc": len(descripcion_normalizada(desc)),
            "tiene_num": 1 if re.search(r"\d", str(desc)) else 0,
        })
    return pd.DataFrame(filas, columns=CATEGORICAS + NUMERICAS)


def entrenar_modelo(catalogo: pd.DataFrame) -> Pipeline:
    """Entrena el clasificador usando el catálogo como datos etiquetados."""
    X = preparar_features(catalogo)
    y = catalogo["codigo_homologado"].astype(str)
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ], remainder="passthrough")),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    pipe.fit(X, y)
    return pipe


def guardar_modelo(pipe: Pipeline, ruta: str) -> None:
    joblib.dump(pipe, ruta)


def cargar_modelo(ruta: str) -> Pipeline:
    return joblib.load(ruta)
