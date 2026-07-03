"""Utilidades de normalización de texto para el emparejamiento."""
from __future__ import annotations

import re
import unicodedata

# Palabras genéricas que no aportan a la identidad del registro y se eliminan
# de la descripción antes de comparar (equivalente a "palabras ruido").
PALABRAS_RUIDO = {
    "PRO", "PLUS", "EDITION", "SERIE", "SERIES", "MODELO", "NUEVO", "GEN",
    "GENERACION", "STANDARD", "BASE", "V2", "V3",
}


def _sin_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalizar(x) -> str:
    """Mayúsculas, sin tildes, sin espacios sobrantes."""
    if x is None:
        return ""
    return _sin_tildes(str(x)).upper().strip()


def token_base(descripcion, marca: str = "") -> str:
    """
    Extrae el 'token base' identificador de una descripción: quita la marca,
    las palabras ruido y los separadores, dejando el núcleo (p. ej.
    'Laptop Gamer X15 Pro' -> 'X15').
    """
    if descripcion is None or str(descripcion).strip() == "":
        return ""
    s = normalizar(descripcion)
    marca_n = normalizar(marca)
    if marca_n and marca_n in s:
        s = s.replace(marca_n, " ")
    for p in PALABRAS_RUIDO:
        s = re.sub(rf"\b{p}\b", " ", s)
    s = re.sub(r"[^A-Z0-9]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        tokens = re.findall(r"[A-Z0-9]+", normalizar(descripcion))
        return tokens[0] if tokens else ""
    # El token base suele ser el fragmento con dígitos (código de modelo)
    con_digito = [t for t in s.split() if re.search(r"\d", t)]
    return con_digito[0] if con_digito else s.split()[0]


def descripcion_normalizada(descripcion) -> str:
    """Normalización agresiva para comparación fuzzy (une letras y números)."""
    s = normalizar(descripcion)
    for p in PALABRAS_RUIDO:
        s = re.sub(rf"\b{p}\b", " ", s)
    s = re.sub(r"([A-Z])\s+(\d)", r"\1\2", s)
    s = re.sub(r"(\d)\s+([A-Z])", r"\1\2", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()
