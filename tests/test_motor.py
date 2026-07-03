"""Pruebas del motor de homologación."""
import pandas as pd

from homologador import MotorHomologacion
from homologador.normalizacion import token_base


CATALOGO = pd.DataFrame([
    {"codigo_homologado": "CAT-1", "categoria": "LAPTOP", "marca": "ACME",
     "descripcion": "ACME X15 Laptop 15", "medida": 15, "valor_referencia": 2500000},
    {"codigo_homologado": "CAT-2", "categoria": "MONITOR", "marca": "GLOBEX",
     "descripcion": "GLOBEX Z9 Monitor 27", "medida": 27, "valor_referencia": 900000},
])


def _motor():
    return MotorHomologacion(catalogo=CATALOGO, tolerancia_medida=2)


def test_token_base_quita_marca_y_ruido():
    assert token_base("ACME X15 Laptop Pro 15", "ACME") == "X15"


def test_match_exacto():
    r = _motor().homologar({"id_registro": "R1", "marca": "ACME",
                            "categoria": "LAPTOP", "descripcion": "ACME X15 Laptop 15",
                            "medida": 15})
    assert r.estado == "OK" and r.codigo_homologado == "CAT-1" and r.nivel == "1_exacto"


def test_match_fuzzy_con_abreviatura():
    r = _motor().homologar({"id_registro": "R2", "marca": "GLOBEX",
                            "categoria": "MONITOR", "descripcion": "GLOBEX Z9 MON 27",
                            "medida": 27})
    assert r.estado == "OK" and r.codigo_homologado == "CAT-2"


def test_sin_marca_es_revisar():
    r = _motor().homologar({"id_registro": "R3", "marca": "DESCONOCIDA",
                            "categoria": "LAPTOP", "descripcion": "algo raro", "medida": 15})
    assert r.estado == "REVISAR"


def test_cache_reusa_grupo():
    m = _motor()
    reg = {"id_registro": "R4", "marca": "ACME", "categoria": "LAPTOP",
           "descripcion": "ACME X15 Laptop 15", "medida": 15}
    m.homologar(reg)
    assert m._clave_grupo(reg) in m._cache
