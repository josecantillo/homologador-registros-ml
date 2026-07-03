"""
Genera datos SINTÉTICOS (sin ningún dato real) para probar el homologador:
- data/ejemplo/catalogo.xlsx  : catálogo de referencia limpio.
- data/ejemplo/registros.xlsx : registros "sucios" (abreviaturas, typos, medidas
  aproximadas) que deben emparejarse contra el catálogo.

    python generar_datos_ejemplo.py
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

random.seed(42)  # reproducible: los datos generados son siempre los mismos

MARCAS = ["ACME", "GLOBEX", "INITECH", "UMBRELLA", "SOYLENT"]
CATEGORIAS = ["LAPTOP", "LAPTOP_GAMING", "DESKTOP", "MONITOR", "TECLADO", "MOUSE"]
MODELOS = ["X15", "Z9", "T400", "R7", "V20", "M8", "K12", "S3"]


def construir_catalogo(n: int = 40) -> pd.DataFrame:
    filas, vistos = [], set()
    cod = 1000
    while len(filas) < n:
        marca = random.choice(MARCAS)
        cat = random.choice(CATEGORIAS)
        modelo = random.choice(MODELOS)
        medida = random.choice([13, 14, 15, 17, 24, 27, 32]) if "LAPTOP" in cat or cat == "MONITOR" \
            else random.choice([1, 2, 3])
        clave = (marca, cat, modelo, medida)
        if clave in vistos:
            continue
        vistos.add(clave)
        cod += 1
        filas.append({
            "codigo_homologado": f"CAT-{cod}",
            "categoria": cat,
            "marca": marca,
            "descripcion": f"{marca} {modelo} {cat.title().replace('_', ' ')} {medida}",
            "medida": medida,
            "valor_referencia": random.randint(200, 3000) * 1000,
        })
    return pd.DataFrame(filas)


def ensuciar(desc: str) -> str:
    """Introduce abreviaturas y ruido típico de datos reales."""
    reempl = {"Laptop": "LPT", "Gaming": "GMR", "Monitor": "MON",
              "Teclado": "TCL", "Mouse": "MSE", "Desktop": "PC"}
    for k, v in reempl.items():
        if random.random() < 0.5:
            desc = desc.replace(k, v)
    if random.random() < 0.3:  # typo simple
        i = random.randint(0, max(len(desc) - 1, 0))
        desc = desc[:i] + desc[i:i + 1].lower() + desc[i + 1:]
    return desc


def construir_registros(catalogo: pd.DataFrame, n: int = 30) -> pd.DataFrame:
    filas = []
    for i in range(n):
        base = catalogo.sample(1, random_state=random.randint(0, 10_000)).iloc[0]
        medida = base["medida"] + random.choice([0, 0, 0, 1, -1])  # a veces aproximada
        filas.append({
            "id_registro": f"REG-{i+1:04d}",
            "categoria": base["categoria"],
            "marca": base["marca"] if random.random() < 0.9 else base["marca"].title(),
            "descripcion": ensuciar(str(base["descripcion"])),
            "medida": medida,
        })
    return pd.DataFrame(filas)


def main() -> None:
    destino = Path(__file__).parent / "data" / "ejemplo"
    destino.mkdir(parents=True, exist_ok=True)
    catalogo = construir_catalogo()
    registros = construir_registros(catalogo)
    catalogo.to_excel(destino / "catalogo.xlsx", index=False)
    registros.to_excel(destino / "registros.xlsx", index=False)
    print(f"Catálogo:  {destino / 'catalogo.xlsx'}  ({len(catalogo)} filas)")
    print(f"Registros: {destino / 'registros.xlsx'}  ({len(registros)} filas)")


if __name__ == "__main__":
    main()
