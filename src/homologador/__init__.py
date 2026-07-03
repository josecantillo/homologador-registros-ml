"""
homologador-registros-ml
========================
Motor de homologación (record linkage) que asocia registros "sucios" contra un
catálogo de referencia mediante una búsqueda progresiva de varios niveles:
claves exactas → jerarquía de categorías → similitud difusa (fuzzy) → modelo ML.

Componentes:
- normalizacion : limpieza y normalización de texto.
- motor         : MotorHomologacion (carga catálogo, empareja, cachea por grupo).
- modelo_ml     : entrenamiento/uso de un clasificador opcional como último nivel.
"""
from .motor import MotorHomologacion, ResultadoHomologacion
from .normalizacion import normalizar, token_base

__all__ = ["MotorHomologacion", "ResultadoHomologacion", "normalizar", "token_base"]
__version__ = "1.0.0"
