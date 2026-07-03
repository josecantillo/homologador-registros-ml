"""
Motor de homologación por búsqueda progresiva.

Empareja un registro de entrada contra un catálogo de referencia probando, en
orden, estrategias de menor a mayor tolerancia. Se detiene en el primer nivel
que produce un candidato. Cachea el resultado por "grupo de características"
para no recalcular registros equivalentes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd
from rapidfuzz import fuzz, process

from .normalizacion import descripcion_normalizada, normalizar, token_base

# Jerarquía de categorías: para cada categoría, lista de categorías del catálogo
# aceptables como homólogas, en orden de preferencia. Configurable por dominio.
JERARQUIA_POR_DEFECTO: dict[str, list[str]] = {
    "LAPTOP_GAMING": ["LAPTOP_GAMING", "LAPTOP", "COMPUTO"],
    "LAPTOP":        ["LAPTOP", "COMPUTO"],
    "DESKTOP":       ["DESKTOP", "COMPUTO"],
    "MONITOR":       ["MONITOR", "PERIFERICO"],
    "TECLADO":       ["TECLADO", "PERIFERICO"],
    "MOUSE":         ["MOUSE", "PERIFERICO"],
}

# Pesos para desempatar candidatos dentro de un mismo nivel.
PESOS = {"marca": 100, "categoria": 90, "token_base": 80, "medida": 60, "fuzzy": 50}


@dataclass
class ResultadoHomologacion:
    id_registro: str
    marca: str
    descripcion_input: str
    codigo_homologado: str = ""
    descripcion_catalogo: str = ""
    valor_referencia: object = ""
    nivel: str = ""
    estado: str = "SIN_MATCH"
    score: float = 0.0


@dataclass
class MotorHomologacion:
    catalogo: pd.DataFrame
    jerarquia: dict[str, list[str]] = field(default_factory=lambda: dict(JERARQUIA_POR_DEFECTO))
    tolerancia_medida: float = 100.0
    umbral_fuzzy: float = 60.0
    modelo_ml: Optional[object] = None          # clasificador opcional (predict)
    _cache: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        df = self.catalogo.copy()
        df["_marca"] = df["marca"].map(normalizar)
        df["_categoria"] = df["categoria"].map(normalizar)
        df["_token_base"] = df.apply(lambda r: token_base(r["descripcion"], r["marca"]), axis=1)
        df["_desc_norm"] = df["descripcion"].map(descripcion_normalizada)
        df["_medida"] = pd.to_numeric(df.get("medida", 0), errors="coerce").fillna(0)
        self.catalogo = df

    # ------------------------------------------------------------------
    def categorias_aceptables(self, categoria: str) -> list[str]:
        cat = normalizar(categoria)
        for clave, lista in self.jerarquia.items():
            if cat == normalizar(clave) or cat in [normalizar(x) for x in lista]:
                return [normalizar(x) for x in lista]
        return [cat] if cat else []

    def _clave_grupo(self, r: dict) -> tuple:
        return (
            normalizar(r.get("marca", "")),
            token_base(r.get("descripcion", ""), r.get("marca", "")),
            normalizar(r.get("categoria", "")),
            round(float(r.get("medida", 0) or 0) / max(self.tolerancia_medida, 1)),
        )

    # ------------------------------------------------------------------
    def homologar(self, registro: dict) -> ResultadoHomologacion:
        """Homologa un registro (dict con marca, descripcion, categoria, medida...)."""
        clave = self._clave_grupo(registro)
        if clave in self._cache:
            base = self._cache[clave]
            return ResultadoHomologacion(
                id_registro=str(registro.get("id_registro", "")),
                marca=str(registro.get("marca", "")),
                descripcion_input=str(registro.get("descripcion", "")),
                **{k: getattr(base, k) for k in
                   ("codigo_homologado", "descripcion_catalogo", "valor_referencia",
                    "nivel", "estado", "score")},
            )
        res = self._buscar(registro)
        self._cache[clave] = res
        return res

    def homologar_lote(
        self, registros: pd.DataFrame,
        callback: Optional[Callable[[int, int], None]] = None,
    ) -> pd.DataFrame:
        filas, total = [], len(registros)
        for i, (_, row) in enumerate(registros.iterrows(), 1):
            r = self.homologar(row.to_dict())
            filas.append(r.__dict__)
            if callback:
                callback(i, total)
        return pd.DataFrame(filas)

    # ------------------------------------------------------------------
    def _resultado(self, registro, fila, nivel, score) -> ResultadoHomologacion:
        return ResultadoHomologacion(
            id_registro=str(registro.get("id_registro", "")),
            marca=str(registro.get("marca", "")),
            descripcion_input=str(registro.get("descripcion", "")),
            codigo_homologado=str(fila.get("codigo_homologado", "")),
            descripcion_catalogo=str(fila.get("descripcion", "")),
            valor_referencia=fila.get("valor_referencia", ""),
            nivel=nivel, estado="OK", score=round(float(score), 1),
        )

    def _buscar(self, registro: dict) -> ResultadoHomologacion:
        df = self.catalogo
        marca = normalizar(registro.get("marca", ""))
        tb = token_base(registro.get("descripcion", ""), registro.get("marca", ""))
        medida = float(registro.get("medida", 0) or 0)
        cats = self.categorias_aceptables(registro.get("categoria", ""))

        df_marca = df[df["_marca"] == marca]
        if df_marca.empty:
            return self._sin_match(registro)

        def por_categoria(sub):
            for c in cats:
                s = sub[sub["_categoria"] == c]
                if not s.empty:
                    return s
            return sub if not cats else sub.iloc[0:0]

        # Nivel 1: marca + categoría(jerarquía) + token base + medida exacta
        c1 = por_categoria(df_marca)
        if tb:
            c1 = c1[c1["_token_base"] == tb]
        if medida > 0:
            c1 = c1[c1["_medida"] == medida]
        if not c1.empty:
            return self._resultado(registro, self._mejor(c1, registro), "1_exacto", 100)

        # Nivel 2: medida flexible (±tolerancia)
        c2 = por_categoria(df_marca)
        if tb:
            c2 = c2[c2["_token_base"] == tb]
        if medida > 0:
            c2 = c2[(c2["_medida"] >= medida - self.tolerancia_medida) &
                    (c2["_medida"] <= medida + self.tolerancia_medida)]
        if not c2.empty:
            return self._resultado(registro, self._mejor(c2, registro), "2_medida_flexible", 90)

        # Nivel 3: token base sin restricción de categoría
        c3 = df_marca[df_marca["_token_base"] == tb] if tb else df_marca.iloc[0:0]
        if not c3.empty:
            return self._resultado(registro, self._mejor(c3, registro), "3_sin_categoria", 80)

        # Nivel 4: fuzzy sobre la descripción dentro de la jerarquía
        c4 = por_categoria(df_marca)
        fila, sc = self._fuzzy(c4, registro)
        if fila is not None:
            return self._resultado(registro, fila, "4_fuzzy_categoria", sc)

        # Nivel 5: fuzzy sobre toda la marca
        fila, sc = self._fuzzy(df_marca, registro)
        if fila is not None:
            return self._resultado(registro, fila, "5_fuzzy_marca", sc)

        # Nivel 6: modelo ML opcional
        if self.modelo_ml is not None:
            cod = self._predecir_ml(registro)
            if cod:
                s = df_marca[df_marca["codigo_homologado"].astype(str) == str(cod)]
                if not s.empty:
                    return self._resultado(registro, s.iloc[0], "6_ml", 55)

        # Nivel 7: último recurso — mejor candidato de la marca
        return self._resultado(registro, self._mejor(df_marca, registro), "7_ultimo_recurso", 40)

    # ------------------------------------------------------------------
    def _fuzzy(self, df, registro):
        if df.empty or "_desc_norm" not in df.columns:
            return None, 0
        objetivo = descripcion_normalizada(registro.get("descripcion", ""))
        if not objetivo:
            return None, 0
        opciones = df["_desc_norm"].tolist()
        match = process.extractOne(objetivo, opciones, scorer=fuzz.ratio)
        if match and match[1] >= self.umbral_fuzzy:
            fila = df[df["_desc_norm"] == match[0]].iloc[0]
            return fila, match[1]
        return None, 0

    def _mejor(self, candidatos, registro):
        if len(candidatos) == 1:
            return candidatos.iloc[0]
        objetivo = descripcion_normalizada(registro.get("descripcion", ""))
        medida = float(registro.get("medida", 0) or 0)
        mejor, mejor_sc = candidatos.iloc[0], -1
        for _, fila in candidatos.iterrows():
            sc = PESOS["marca"]
            sc += fuzz.ratio(objetivo, fila["_desc_norm"]) / 100 * PESOS["fuzzy"]
            if medida and fila["_medida"]:
                sc -= min(abs(fila["_medida"] - medida) / 10, PESOS["medida"])
            if sc > mejor_sc:
                mejor, mejor_sc = fila, sc
        return mejor

    def _predecir_ml(self, registro):
        try:
            from .modelo_ml import preparar_features
            X = preparar_features([registro])
            return self.modelo_ml.predict(X)[0]
        except Exception:
            return None

    def _sin_match(self, registro) -> ResultadoHomologacion:
        return ResultadoHomologacion(
            id_registro=str(registro.get("id_registro", "")),
            marca=str(registro.get("marca", "")),
            descripcion_input=str(registro.get("descripcion", "")),
            estado="REVISAR", nivel="sin_marca",
        )
