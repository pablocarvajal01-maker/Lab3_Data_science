"""Une varios csv de entrenamiento (formato de 784 columnas) en uno solo para KNIME

- valida que la cabecera de cada archivo sea la esperada
- descarta posiciones repetidas (gana la del primer archivo que se pase)
- renumera position_id desde 1 para que no se repitan entre archivos

uso:
  python src/unir_datasets.py data/chess_pro_782.csv data/humanos.csv --salida data/chess_union.csv
"""
import argparse
import csv
import hashlib
import os
import sys

from partidas_a_dataset import CABECERA

IDX_CP = 769  # id + 768 casillas, luego cp


def clave(partes):
    # la posicion es todo menos el id y el cp
    texto = ",".join(partes[1:IDX_CP] + partes[IDX_CP + 1:])
    return hashlib.blake2b(texto.encode(), digest_size=8).digest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entradas", nargs="+", help="csv a unir, en orden de prioridad")
    ap.add_argument("--salida", default="data/chess_union.csv")
    args = ap.parse_args()

    cabecera = ",".join(CABECERA)
    vistas = set()
    nuevo_id = 0
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)

    with open(args.salida, "w", encoding="utf-8", newline="") as out:
        out.write(cabecera + "\n")
        for ruta in args.entradas:
            if os.path.abspath(ruta) == os.path.abspath(args.salida):
                sys.exit("la salida no puede ser una de las entradas")
            leidas = repetidas = 0
            with open(ruta, encoding="utf-8-sig", newline="") as f:
                if ",".join(next(csv.reader([f.readline()]), [])) != cabecera:
                    sys.exit(f"{ruta}: la cabecera no coincide con la de KNIME")
                for linea in f:
                    linea = linea.strip()
                    if not linea:
                        continue
                    partes = linea.split(",")
                    if len(partes) != len(CABECERA):
                        sys.exit(f"{ruta}: fila con {len(partes)} columnas, esperaba {len(CABECERA)}")
                    leidas += 1
                    k = clave(partes)
                    if k in vistas:
                        repetidas += 1
                        continue
                    vistas.add(k)
                    nuevo_id += 1
                    partes[0] = str(nuevo_id)
                    out.write(",".join(partes) + "\n")
            print(f"{ruta}: {leidas} filas, {repetidas} repetidas, {leidas - repetidas} nuevas")
    print(f"listo: {nuevo_id} filas en {args.salida}")


if __name__ == "__main__":
    main()