#!/usr/bin/env python3
"""

Interfaz de consola para probar el modelo entrenado (.h5) con el motor de
motor_ajedrez.py.

Ejemplos:
  # Jugar contra el bot (usa 'material' para probar sin modelo)
  python src/jugar_consola.py jugar --modelo models/modelo_ajedrez_entrenado.h5 --color blancas

  # Si el modelo se entreno con variables adicionales (mismo orden del catalogo)
  python src/jugar_consola.py jugar --modelo models/m.h5 --extras material_balance,legal_moves

  # Bot vs jugador aleatorio (10 partidas, profundidad 1 = igual que la Liga)
  python src/jugar_consola.py torneo --modelo models/m.h5 --rival aleatorio --partidas 10

  # Dos modelos entre si
  python src/jugar_consola.py torneo --modelo models/a.h5 --rival modelo --modelo-rival models/b.h5

  # Estimar ELO contra Stockfish con fuerza limitada
  python src/jugar_consola.py elo --modelo models/m.h5 --stockfish C:/ruta/stockfish.exe --elo-sf 1400 --partidas 20
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys

import chess
import chess.pgn

from motor_ajedrez import CATALOGO, cargar_motor

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PGN_HUMANO = os.path.join(RAIZ, "data", "partidas_humano.pgn")


# Utilidades
def parsear_extras(texto: str):
    texto = (texto or "").strip()
    if not texto:
        return ()
    if texto.lower() == "todas":
        return CATALOGO
    return tuple(t.strip() for t in texto.split(",") if t.strip())


BLANCA = "\033[1;97m"   # piezas blancas: blanco brillante
NEGRA = "\033[1;93m"    # piezas negras: amarillo brillante
RESET = "\033[0m"


def dibujar(board: chess.Board, orientacion: bool, ascii_: bool, color: bool = True) -> str:
    """Tablero con celdas amplias (5 de ancho). Todas las piezas usan el mismo
    simbolo (contorno) y el bando se distingue por color; asi se evita el peon
    negro Unicode que Windows dibuja como emoji."""
    filas = range(7, -1, -1) if orientacion == chess.WHITE else range(8)
    cols = range(8) if orientacion == chess.WHITE else range(7, -1, -1)
    ancho = 5

    def simbolo(p: chess.Piece) -> str:
        if ascii_:
            s = p.symbol()
        else:
            s = chess.Piece(p.piece_type, chess.WHITE).unicode_symbol()
        if color:
            s = (BLANCA if p.color == chess.WHITE else NEGRA) + s + RESET
        return s

    def borde(izq: str, med: str, der: str) -> str:
        return "   " + izq + med.join(["\u2500" * ancho] * 8) + der

    lineas = [borde("\u250c", "\u252c", "\u2510")]
    for i, r in enumerate(filas):
        celdas = []
        for c in cols:
            p = board.piece_at(chess.square(c, r))
            if p:
                s = simbolo(p)
            else:
                s = "\u00b7" if (c + r) % 2 == 1 else " "
            celdas.append(" " * 2 + s + " " * 2)
        lineas.append(f" {r + 1} \u2502" + "\u2502".join(celdas) + "\u2502")
        lineas.append(borde("\u251c", "\u253c", "\u2524") if i < 7 else borde("\u2514", "\u2534", "\u2518"))
    lineas.append("    " + "".join(f"  {chess.FILE_NAMES[c]}   " for c in cols))
    return "\n".join(lineas)


def texto_resultado(board: chess.Board) -> str:
    return board.result(claim_draw=True)


def guardar_pgn(ruta: str, board: chess.Board, blancas: str, negras: str, resultado: str) -> None:
    juego = chess.pgn.Game.from_board(board)
    juego.headers["White"] = blancas
    juego.headers["Black"] = negras
    juego.headers["Result"] = resultado
    os.makedirs(os.path.dirname(os.path.abspath(ruta)), exist_ok=True)
    with open(ruta, "a", encoding="utf-8") as f:
        print(juego, file=f, end="\n\n")


# Humano vs bot
def pedir_jugada(board: chess.Board):
    while True:
        texto = input("Tu jugada (ej. e4, Nf3, e2e4; 'salir' para terminar): ").strip()
        if texto.lower() in ("salir", "exit", "q"):
            return None
        try:
            return board.parse_san(texto)
        except ValueError:
            pass
        try:
            m = chess.Move.from_uci(texto)
            if m in board.legal_moves:
                return m
        except ValueError:
            pass
        print("Jugada no valida. Prueba con notacion SAN (Nf3) o UCI (g1f3)")


def guardar_humano(args, board: chess.Board, humano: bool, resultado: str) -> None:
    # guarda la partida para reentrenar despues (ver partidas_a_dataset.py)
    if args.sin_guardar or not board.move_stack:
        return
    bot = f"Bot ({os.path.basename(args.modelo)})"
    blancas, negras = ("Humano", bot) if humano == chess.WHITE else (bot, "Humano")
    guardar_pgn(args.pgn, board, blancas, negras, resultado)
    print(f"Partida guardada en {args.pgn}")
    print(f"Para reentrenar: python src/partidas_a_dataset.py {args.pgn} --stockfish RUTA_STOCKFISH")


def cmd_jugar(args) -> None:
    motor = cargar_motor(args.modelo, parsear_extras(args.extras), args.ep_modo)
    humano = chess.WHITE if args.color == "blancas" else chess.BLACK
    board = chess.Board()
    while not board.is_game_over(claim_draw=True):
        print()
        print(dibujar(board, humano, args.ascii, not args.sin_color))
        if board.turn == humano:
            m = pedir_jugada(board)
            if m is None:
                print("Partida abandonada.")
                guardar_humano(args, board, humano, "*")
                return
            print(f"Tu jugada: {board.san(m)}")
        else:
            r = motor.elegir_jugada(board, args.profundidad, args.tiempo)
            m = r.jugada
            print(
                f"Bot juega {board.san(m)}  (eval {r.puntaje:+.3f} desde blancas, "
                f"prof {r.profundidad}, {r.nodos} nodos, {r.evals_red} evals de red, {r.segundos:.2f}s)"
            )
        board.push(m)
    print()
    print(dibujar(board, humano, args.ascii, not args.sin_color))
    print("Resultado:", texto_resultado(board))
    guardar_humano(args, board, humano, texto_resultado(board))


# Partidas automaticas
def jugar_partida(mover_blancas, mover_negras, rng: random.Random,
                  apertura_aleatoria: int = 0, max_plies: int = 200):
    """Devuelve (tablero_final, resultado). Las primeras `apertura_aleatoria`
    semijugadas se eligen al azar para que las partidas no sean todas iguales."""
    board = chess.Board()
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
        if len(board.move_stack) < apertura_aleatoria:
            m = rng.choice(list(board.legal_moves))
        else:
            m = (mover_blancas if board.turn == chess.WHITE else mover_negras)(board)
        board.push(m)
    if board.is_game_over(claim_draw=True):
        return board, texto_resultado(board)
    return board, "1/2-1/2"  # adjudicada como tablas por largo


def estimar_elo(g: int, e: int, p: int, elo_rival: float):
    """Rendimiento ELO a partir del marcador, con intervalo ~95% (aproximado)"""
    n = g + e + p
    s = (g + 0.5 * e) / n
    var = (g * (1 - s) ** 2 + e * (0.5 - s) ** 2 + p * (0 - s) ** 2) / n
    se = math.sqrt(var / n)

    def a_elo(x: float) -> float:
        x = min(max(x, 0.5 / n), 1 - 0.5 / n)
        return elo_rival + 400 * math.log10(x / (1 - x))

    return a_elo(s), a_elo(s - 1.96 * se), a_elo(s + 1.96 * se), s


def jugar_serie(mover_bot, mover_rival, n_partidas: int, args, nombre_bot: str, nombre_rival: str):
    rng = random.Random(args.semilla)
    g = e = p = 0
    for i in range(n_partidas):
        bot_blancas = (i % 2 == 0)
        mb, mn = (mover_bot, mover_rival) if bot_blancas else (mover_rival, mover_bot)
        board, res = jugar_partida(mb, mn, rng, args.apertura_aleatoria, args.max_plies)
        puntos_bot = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
        if not bot_blancas:
            puntos_bot = 1.0 - puntos_bot if res in ("1-0", "0-1") else 0.5
        if puntos_bot == 1.0:
            g += 1
        elif puntos_bot == 0.5:
            e += 1
        else:
            p += 1
        color = "blancas" if bot_blancas else "negras"
        print(f"Partida {i + 1}/{n_partidas}: bot con {color} -> {res}  "
              f"[{len(board.move_stack)} semijugadas]  acumulado +{g} ={e} -{p}")
        if args.pgn:
            blancas, negras = (nombre_bot, nombre_rival) if bot_blancas else (nombre_rival, nombre_bot)
            guardar_pgn(args.pgn, board, blancas, negras, res)
    return g, e, p


def agregar_comunes(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--modelo", required=True, help="ruta al .h5 (o 'material' para probar sin modelo)")
    sp.add_argument("--extras", default="", help="variables adicionales del catalogo, separadas por coma, o 'todas'")
    sp.add_argument("--ep-modo", choices=["legal", "fen"], default="legal",
                    help="como se marca la captura al paso (ver README/guia)")


def cmd_torneo(args) -> None:
    bot = cargar_motor(args.modelo, parsear_extras(args.extras), args.ep_modo)
    mover_bot = lambda b: bot.elegir_jugada(b, args.profundidad, args.tiempo).jugada
    rng_rival = random.Random(args.semilla + 1)
    if args.rival == "aleatorio":
        mover_rival = lambda b: rng_rival.choice(list(b.legal_moves))
        nombre_rival = "aleatorio"
    else:
        if not args.modelo_rival:
            sys.exit("Con --rival modelo hay que indicar --modelo-rival.")
        rival = cargar_motor(args.modelo_rival, parsear_extras(args.extras_rival), args.ep_modo)
        mover_rival = lambda b: rival.elegir_jugada(b, args.profundidad_rival, args.tiempo).jugada
        nombre_rival = args.modelo_rival
    g, e, p = jugar_serie(mover_bot, mover_rival, args.partidas, args, args.modelo, nombre_rival)
    print(f"\nMarcador del bot: {g} ganadas, {e} tablas, {p} perdidas "
          f"({(g + 0.5 * e) / args.partidas:.1%} de los puntos)")


def cmd_elo(args) -> None:
    import chess.engine

    bot = cargar_motor(args.modelo, parsear_extras(args.extras), args.ep_modo)
    mover_bot = lambda b: bot.elegir_jugada(b, args.profundidad, args.tiempo).jugada
    sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    try:
        opcion = sf.options.get("UCI_Elo")
        try:
            sf.configure({"UCI_LimitStrength": True, "UCI_Elo": args.elo_sf})
        except chess.engine.EngineError as err:
            rango = f" (rango permitido: {opcion.min}-{opcion.max})" if opcion else ""
            sys.exit(f"Stockfish no acepto UCI_Elo={args.elo_sf}{rango}: {err}")
        mover_rival = lambda b: sf.play(b, chess.engine.Limit(time=args.tiempo_sf)).move
        g, e, p = jugar_serie(mover_bot, mover_rival, args.partidas, args, args.modelo, f"Stockfish {args.elo_sf}")
    finally:
        sf.quit()
    elo, lo, hi, s = estimar_elo(g, e, p, args.elo_sf)
    print(f"\nMarcador del bot: {g} ganadas, {e} tablas, {p} perdidas ({s:.1%} de los puntos)")
    print(f"ELO estimado: {elo:.0f}  (intervalo ~95%: {lo:.0f} a {hi:.0f})")
    print("Ojo: es una referencia local. La escala de UCI_Elo de Stockfish no es la de la plataforma,\n"
          "y con pocas partidas el intervalo es muy ancho.")


def main() -> None:
    if os.name == "nt":
        os.system("")  # activa los colores ANSI en la consola de Windows
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # tablero Unicode en consolas de Windows
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Probar el modelo de ajedrez con el motor Alfa-Beta")
    sub = ap.add_subparsers(dest="cmd", required=True)

    j = sub.add_parser("jugar", help="humano contra el bot")
    agregar_comunes(j)
    j.add_argument("--color", choices=["blancas", "negras"], default="blancas", help="tu color")
    j.add_argument("--profundidad", type=int, default=2)
    j.add_argument("--tiempo", type=float, default=None, help="segundos maximos por jugada")
    j.add_argument("--ascii", action="store_true", help="piezas como letras (P, n, ...) en vez de simbolos")
    j.add_argument("--sin-color", action="store_true", help="sin colores (si tu consola no los soporta)")
    j.add_argument("--pgn", default=PGN_HUMANO, help="archivo donde guardar la partida para reentrenar")
    j.add_argument("--sin-guardar", action="store_true", help="no guardar la partida")
    j.set_defaults(func=cmd_jugar)

    t = sub.add_parser("torneo", help="el bot contra un jugador aleatorio u otro modelo")
    agregar_comunes(t)
    t.add_argument("--rival", choices=["aleatorio", "modelo"], default="aleatorio")
    t.add_argument("--modelo-rival", default=None)
    t.add_argument("--extras-rival", default="")
    t.add_argument("--profundidad", type=int, default=1)
    t.add_argument("--profundidad-rival", type=int, default=1)
    t.add_argument("--tiempo", type=float, default=None)
    t.add_argument("--partidas", type=int, default=10)
    t.add_argument("--apertura-aleatoria", type=int, default=4, help="semijugadas iniciales al azar")
    t.add_argument("--max-plies", type=int, default=200)
    t.add_argument("--semilla", type=int, default=0)
    t.add_argument("--pgn", default=None, help="archivo donde guardar las partidas")
    t.set_defaults(func=cmd_torneo)

    e = sub.add_parser("elo", help="estimar ELO contra Stockfish con fuerza limitada")
    agregar_comunes(e)
    e.add_argument("--stockfish", required=True, help="ruta al ejecutable de Stockfish")
    e.add_argument("--elo-sf", type=int, default=1400)
    e.add_argument("--tiempo-sf", type=float, default=0.1, help="segundos por jugada de Stockfish")
    e.add_argument("--profundidad", type=int, default=1)
    e.add_argument("--tiempo", type=float, default=None)
    e.add_argument("--partidas", type=int, default=20)
    e.add_argument("--apertura-aleatoria", type=int, default=4)
    e.add_argument("--max-plies", type=int, default=200)
    e.add_argument("--semilla", type=int, default=0)
    e.add_argument("--pgn", default=None)
    e.set_defaults(func=cmd_elo)

    args = ap.parse_args()
    try:
        args.func(args)
    except ValueError as err:
        sys.exit(f"Error: {err}")


if __name__ == "__main__":
    main()