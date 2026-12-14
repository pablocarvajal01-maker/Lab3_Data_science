#!/usr/bin/env python3
"""
torneo.py

Torneo todos contra todos entre modelos .h5, con un solo modelo juega contra material

  python src/torneo.py modelos/a.h5 modelos/b.h5
  python src/torneo.py modelos/a.h5 modelos/b.h5@material_balance,phase --rondas 10

Despues del @ van las variables extra del modelo, si tiene
"""
from __future__ import annotations

import argparse
import itertools
import os
import random

import chess
import chess.pgn

from motor_ajedrez import cargar_motor

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def apertura(rng: random.Random, plies: int) -> list:
    """jugadas al azar pa que las partidas no salgan todas iguales"""
    while True:
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if not board.is_game_over():
            return list(board.move_stack)


def jugar(blancas, negras, inicio: list, profundidad: int, max_plies: int):
    board = chess.Board()
    for m in inicio:
        board.push(m)
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        motor = blancas if board.turn == chess.WHITE else negras
        board.push(motor.elegir_jugada(board, profundidad=profundidad).jugada)
    # si llega al limite de jugadas cuenta como tablas
    resultado = board.result(claim_draw=True)
    return board, "1/2-1/2" if resultado == "*" else resultado


def main() -> None:
    ap = argparse.ArgumentParser(description="Torneo entre modelos")
    ap.add_argument("modelos", nargs="+", help="rutas .h5 o la palabra material")
    ap.add_argument("--rondas", type=int, default=5, help="aperturas por pareja, cada una con ambos colores")
    ap.add_argument("--profundidad", type=int, default=1, help="semijugadas que mira cada motor")
    ap.add_argument("--apertura", type=int, default=6, help="semijugadas al azar al inicio")
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "salidas", "torneo.pgn"))
    args = ap.parse_args()

    specs = args.modelos if len(args.modelos) > 1 else args.modelos + ["material"]
    motores = {}
    for spec in specs:
        ruta, _, extras = spec.partition("@")
        base = os.path.splitext(os.path.basename(ruta))[0]
        nombre, n = base, 2
        while nombre in motores:
            nombre, n = f"{base}_{n}", n + 1
        print(f"cargando {nombre}")
        motores[nombre] = cargar_motor(ruta, [e for e in extras.split(",") if e])

    tabla = {n: [0.0, 0, 0, 0] for n in motores}  # puntos, ganadas, tablas, perdidas
    rng = random.Random(args.semilla)
    aperturas = [apertura(rng, args.apertura) for _ in range(args.rondas)]
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)

    with open(args.salida, "w", encoding="utf-8") as f:
        for a, b in itertools.combinations(motores, 2):
            for ronda, inicio in enumerate(aperturas, start=1):
                for w, n in ((a, b), (b, a)):
                    board, res = jugar(motores[w], motores[n], inicio, args.profundidad, args.max_plies)
                    juego = chess.pgn.Game.from_board(board)
                    juego.headers.update({"White": w, "Black": n, "Result": res, "Round": str(ronda)})
                    print(juego, file=f, end="\n\n", flush=True)
                    pts_w = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
                    for nombre, pts in ((w, pts_w), (n, 1 - pts_w)):
                        tabla[nombre][0] += pts
                        tabla[nombre][{1.0: 1, 0.5: 2, 0.0: 3}[pts]] += 1
                    print(f"  {w} vs {n}: {res}")

    print(f"\n{'modelo':30} {'pts':>6} {'G':>4} {'T':>4} {'P':>4}")
    for nombre, (pts, g, t, p) in sorted(tabla.items(), key=lambda x: -x[1][0]):
        print(f"{nombre:30} {pts:6.1f} {g:4} {t:4} {p:4}")
    print(f"\npartidas guardadas en {args.salida}")


if __name__ == "__main__":
    main()