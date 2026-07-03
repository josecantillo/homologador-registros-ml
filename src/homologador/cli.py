"""
Orquestador por línea de comandos.

Empareja un archivo de registros contra un catálogo de referencia y guarda el
resultado. Opcionalmente entrena/usa un modelo ML como nivel adicional.

    python -m homologador.cli --catalogo data/ejemplo/catalogo.xlsx \
                              --registros data/ejemplo/registros.xlsx \
                              --salida salida.xlsx --con-ml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from .modelo_ml import entrenar_modelo
from .motor import MotorHomologacion


def _leer(ruta: str) -> pd.DataFrame:
    return pd.read_csv(ruta) if ruta.lower().endswith(".csv") else pd.read_excel(ruta)


def main() -> None:
    p = argparse.ArgumentParser(description="Homologa registros contra un catálogo.")
    p.add_argument("--catalogo", required=True)
    p.add_argument("--registros", required=True)
    p.add_argument("--salida", default="salida_homologacion.xlsx")
    p.add_argument("--con-ml", action="store_true", help="Usa un modelo ML como nivel extra.")
    args = p.parse_args()

    catalogo = _leer(args.catalogo)
    registros = _leer(args.registros)

    modelo = None
    if args.con_ml:
        print("Entrenando modelo ML con el catálogo...")
        modelo = entrenar_modelo(catalogo)

    motor = MotorHomologacion(catalogo=catalogo, modelo_ml=modelo)

    barra = tqdm(total=len(registros), desc="Homologando")
    resultado = motor.homologar_lote(registros, callback=lambda i, t: barra.update(1))
    barra.close()

    destino = Path(args.salida)
    if destino.suffix.lower() == ".csv":
        resultado.to_csv(destino, index=False, encoding="utf-8-sig")
    else:
        resultado.to_excel(destino, index=False)

    total = len(resultado)
    ok = int((resultado["estado"] == "OK").sum())
    print(f"\nHomologados: {ok}/{total}")
    print(resultado["nivel"].value_counts().to_string())
    print(f"Resultado guardado en: {destino}")


if __name__ == "__main__":
    main()
