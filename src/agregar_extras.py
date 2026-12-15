"""Agrega a un csv de entrenamiento las variables extra de la plataforma

Lee el tablero de cada fila (768 casillas, turno, enroques, al paso), calcula las variables
con la misma funcion que usa el motor y las pone como columnas al final
No necesita Stockfish, sirve con cualquier csv de 784 columnas (el original, los de jugadores
historicos, los de partidas humanas) y no cambia las columnas que ya estaban

Por defecto: attacked_white, attacked_black, side_in_check, phase
En KNIME las columnas nuevas entran como entradas despues de las 14 de reglas

uso:
  python src/agregar_extras.py data/chess_union.csv
  python src/agregar_extras.py data/chess_union.csv --salida data/chess_union_extras.csv --procesos 6
"""
import argparse
import csv
import multiprocessing as mp
import os
import sys
import time
from collections import deque

import chess

from motor_ajedrez import _valor_extra, ordenar_extras
from partidas_a_dataset import CABECERA

EXTRAS_DEFECTO = "attacked_white,attacked_black,side_in_check,phase"
SIMBOLOS = "PNBRQKpnbrqk"
ENROQUES = (chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)  # K Q k q
IDX_TURNO = 770  # position_id, 768 casillas, cp y despues las reglas
IDX_ENROQUE = 771
IDX_EP = 775
IDX_EP_DISP = 783


def es_uno(s):
    return s != "0" and float(s) > 0.5


def tablero_desde_fila(partes):
    """reconstruye el tablero de una fila del dataset (partes = valores ya separados)"""
    b = chess.Board(None)
    for i in range(768):
        if es_uno(partes[1 + i]):
            b.set_piece_at(i % 64, chess.Piece.from_symbol(SIMBOLOS[i // 64]))
    b.turn = es_uno(partes[IDX_TURNO])
    derechos = 0
    for k in range(4):
        if es_uno(partes[IDX_ENROQUE + k]):
            derechos |= ENROQUES[k]
    b.castling_rights = derechos
    if es_uno(partes[IDX_EP_DISP]):
        for f in range(8):
            if es_uno(partes[IDX_EP + f]):
                b.ep_square = chess.square(f, 5 if b.turn else 2)
    return b


def formato(v):
    return str(int(v)) if v == int(v) else format(v, ".6g")


def extras_de_fila(partes, nombres):
    b = tablero_desde_fila(partes)
    return [formato(_valor_extra(b, n)) for n in nombres]


def procesar_bloque(args):
    lineas, nombres = args
    salida = []
    for linea in lineas:
        linea = linea.rstrip("\r\n")
        partes = linea.split(",")
        if len(partes) != len(CABECERA):
            raise ValueError(f"fila con {len(partes)} columnas, esperaba {len(CABECERA)}")
        salida.append(linea + "," + ",".join(extras_de_fila(partes, nombres)))
    return salida


def bloques(f, tam):
    bloque = []
    for linea in f:
        if linea.strip():
            bloque.append(linea)
            if len(bloque) == tam:
                yield bloque
                bloque = []
    if bloque:
        yield bloque


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("entrada", help="csv de 784 columnas")
    ap.add_argument("--salida", default=None, help="por defecto <entrada>_extras.csv")
    ap.add_argument("--extras", default=EXTRAS_DEFECTO, help="variables del catalogo, separadas por coma")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    nombres = list(ordenar_extras([t.strip() for t in args.extras.split(",") if t.strip()]))
    if not nombres:
        sys.exit("No indicaste variables extra")
    salida = args.salida or os.path.splitext(args.entrada)[0] + "_extras.csv"
    if os.path.abspath(salida) == os.path.abspath(args.entrada):
        sys.exit("la salida no puede ser la entrada")

    with open(args.entrada, encoding="utf-8-sig", newline="") as f, \
            open(salida, "w", encoding="utf-8", newline="") as out:
        cab = next(csv.reader([f.readline()]))
        if cab != CABECERA:
            sys.exit(f"{args.entrada}: la cabecera no tiene las 784 columnas esperadas ({len(cab)} columnas)")
        out.write(",".join(CABECERA + nombres) + "\n")
        t0 = time.perf_counter()
        filas = 0
        pendientes = deque()

        def vaciar(hasta):
            nonlocal filas
            while len(pendientes) > hasta:
                res = pendientes.popleft().get()
                out.write("\n".join(res) + "\n")
                filas += len(res)
                if filas % 100_000 < len(res):
                    print(f"  {filas} filas  |  {filas / (time.perf_counter() - t0):.0f} filas/s")

        with mp.Pool(args.procesos) as pool:
            for b in bloques(f, 2000):
                pendientes.append(pool.apply_async(procesar_bloque, ((b, nombres),)))
                vaciar(args.procesos * 3)  # no acumula el archivo entero en memoria
            vaciar(0)
    print(f"listo: {filas} filas con {len(nombres)} variables extra ({', '.join(nombres)}) -> {salida}")


if __name__ == "__main__":
    main()