#!/usr/bin/env python3
"""
analizar_modelo.py

Diagnostico del modelo pa decidir como mejorarlo. Hace dos cosas:

 1. PRUEBA DE SIMETRIA: una posicion y su espejo (colores intercambiados) deben
    tener evaluaciones opuestas. Mide cuanto se aleja el modelo de eso y guarda
    las peores posiciones. Un sesgo sistematico se corrige aumentando los datos
    de entrenamiento con los espejos (etiqueta negada)

 2. MINERIA DE ERRORES: juega partidas del bot contra un jugador aleatorio y
    marca las jugadas con errores simples (no jugar un mate en 1, dejar un mate
    en 1 al rival, dejar una pieza colgada). Guarda las posiciones en un CSV y,
    si se indica Stockfish, las etiqueta con centipeones (cp) para reentrenar
    (las etiquetas de motor se usan fuera de las partidas, como permite la guia)

Ejemplos:
  python src/analizar_modelo.py --modelo models/m.h5
  python src/analizar_modelo.py --modelo models/m.h5 --extras material_balance,legal_moves \\
         --partidas 40 --stockfish C:/ruta/stockfish.exe

Los resultados se guardan en la carpeta --salida (por defecto 'salidas/')
Las posiciones que uses para reentrenar deben salir solo del conjunto de
entrenamiento, nunca de validacion ni de prueba
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys

import numpy as np
import chess

from jugar_consola import parsear_extras
from motor_ajedrez import VALOR_PIEZA, cargar_motor, posiciones_aleatorias

CP_MATE = 10_000  # valor en cp que se asigna a un mate al etiquetar con Stockfish


# 1. Simetria
def analizar_simetria(motor, n: int, rng: random.Random, salida: str):
    ev = motor.ev
    pos = posiciones_aleatorias(n, rng)
    X = np.stack([ev.fila(b) for b in pos])
    Xm = np.stack([ev.fila(b.mirror()) for b in pos])
    e = np.asarray(ev.predecir(X), dtype=np.float64).reshape(-1)
    em = np.asarray(ev.predecir(Xm), dtype=np.float64).reshape(-1)
    suma = e + em  # deberia ser ~0 si el modelo es antisimetrico

    turno_blancas = np.array([b.turn == chess.WHITE for b in pos])
    abs_e = max(float(np.mean(np.abs(e))), 1e-12)
    corr = float(np.corrcoef(e, em)[0, 1]) if np.std(e) > 0 and np.std(em) > 0 else float("nan")
    res = {
        "n": n,
        "correlacion_e_vs_espejo": corr,  # ideal: -1
        "error_relativo": float(np.mean(np.abs(suma)) / abs_e),  # ideal: 0
        "sesgo_hacia_blancas": float(np.mean(suma) / 2),  # >0: favorece a blancas de mas
        "dif_turno_blancas_menos_negras": float(
            np.mean(e[turno_blancas]) - np.mean(e[~turno_blancas])
        ) if turno_blancas.any() and (~turno_blancas).any() else float("nan"),
    }

    orden = np.argsort(-np.abs(suma))[:50]
    with open(os.path.join(salida, "simetria_peores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fen", "eval", "eval_espejo", "suma"])
        for i in orden:
            w.writerow([pos[i].fen(), f"{e[i]:.6f}", f"{em[i]:.6f}", f"{suma[i]:.6f}"])
    return res


# 2. Mineria de errores
def _es_mate(board: chess.Board, m: chess.Move) -> bool:
    board.push(m)
    r = board.is_checkmate()
    board.pop()
    return r


def _motivos_de_error(board: chess.Board, m: chess.Move):
    """Evalua la jugada `m` antes de jugarla, devuelve (motivos, fen_despues)"""
    motivos = []
    yo = board.turn
    legales = list(board.legal_moves)

    # Capturas propias (material que gana el bot con esta jugada)
    ganado = 0
    if board.is_capture(m):
        ganado = VALOR_PIEZA[board.piece_type_at(m.to_square) or chess.PAWN]

    if not _es_mate(board, m) and any(_es_mate(board, x) for x in legales if x != m):
        motivos.append("mate_perdido")

    board.push(m)
    respuestas = list(board.legal_moves)
    if any(_es_mate(board, x) for x in respuestas):
        motivos.append("deja_mate_en_1")
    perdida = 0
    for x in respuestas:
        if board.is_capture(x):
            victima = board.piece_type_at(x.to_square) or chess.PAWN
            atacante = board.piece_type_at(x.from_square)
            defendida = board.is_attacked_by(yo, x.to_square)
            ganancia = VALOR_PIEZA[victima] - (VALOR_PIEZA[atacante] if defendida else 0)
            perdida = max(perdida, ganancia)
    if perdida - ganado >= 2:
        motivos.append("pieza_colgada")
    fen_despues = board.fen()
    board.pop()
    return motivos, fen_despues


def _cp(sf, board: chess.Board, tiempo: float):
    import chess.engine

    if board.is_game_over():
        return None
    info = sf.analyse(board, chess.engine.Limit(time=tiempo))
    return info["score"].white().score(mate_score=CP_MATE)


def minar_errores(motor, partidas: int, profundidad: int, rng: random.Random,
                  max_plies: int, sf, tiempo_sf: float, salida: str):
    filas = []
    g = e = p = 0
    jugadas_bot = 0
    for i in range(partidas):
        bot_color = chess.WHITE if i % 2 == 0 else chess.BLACK
        board = chess.Board()
        while not board.is_game_over(claim_draw=True) and len(board.move_stack) < max_plies:
            if board.turn == bot_color:
                r = motor.elegir_jugada(board, profundidad)
                motivos, fen_despues = _motivos_de_error(board, r.jugada)
                jugadas_bot += 1
                if motivos:
                    filas.append({
                        "fen_antes": board.fen(),
                        "jugada": board.san(r.jugada),
                        "motivos": "|".join(motivos),
                        "eval_modelo": f"{r.puntaje:.6f}",
                        "fen_despues": fen_despues,
                        "partida": i + 1,
                    })
                board.push(r.jugada)
            else:
                board.push(rng.choice(list(board.legal_moves)))
        res = board.result(claim_draw=True) if board.is_game_over(claim_draw=True) else "1/2-1/2"
        if res == "1/2-1/2" or res == "*":
            e += 1
        elif (res == "1-0") == (bot_color == chess.WHITE):
            g += 1
        else:
            p += 1
        print(f"  partida {i + 1}/{partidas}: bot con {'blancas' if bot_color else 'negras'} -> {res}  "
              f"(errores marcados hasta ahora: {len(filas)})")

    campos = ["fen_antes", "jugada", "motivos", "eval_modelo", "fen_despues", "partida"]
    if sf is not None:
        print("  etiquetando con Stockfish...")
        campos += ["cp_antes", "cp_despues"]
        for fila in filas:
            fila["cp_antes"] = _cp(sf, chess.Board(fila["fen_antes"]), tiempo_sf)
            fila["cp_despues"] = _cp(sf, chess.Board(fila["fen_despues"]), tiempo_sf)

    with open(os.path.join(salida, "errores_modelo.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(filas)

    por_motivo = {}
    for fila in filas:
        for mtv in fila["motivos"].split("|"):
            por_motivo[mtv] = por_motivo.get(mtv, 0) + 1
    return {
        "marcador": (g, e, p),
        "jugadas_bot": jugadas_bot,
        "errores": len(filas),
        "por_motivo": por_motivo,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Diagnostico del modelo de ajedrez")
    ap.add_argument("--modelo", required=True, help="ruta al .h5 (o 'material' para probar el script)")
    ap.add_argument("--extras", default="")
    ap.add_argument("--ep-modo", choices=["legal", "fen"], default="legal")
    ap.add_argument("--n-simetria", type=int, default=500, help="posiciones para la prueba de espejo")
    ap.add_argument("--partidas", type=int, default=20, help="partidas contra un jugador aleatorio")
    ap.add_argument("--profundidad", type=int, default=1, help="1 = igual que la Liga")
    ap.add_argument("--max-plies", type=int, default=200)
    ap.add_argument("--stockfish", default=None, help="ruta a Stockfish para etiquetar con cp (opcional)")
    ap.add_argument("--tiempo-sf", type=float, default=0.1)
    ap.add_argument("--salida", default="salidas")
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.makedirs(args.salida, exist_ok=True)
    rng = random.Random(args.semilla)
    try:
        motor = cargar_motor(args.modelo, parsear_extras(args.extras), args.ep_modo)
    except ValueError as err:
        sys.exit(f"Error: {err}")

    lineas = []

    def decir(t=""):
        print(t)
        lineas.append(t)

    decir("== 1. Simetria (posicion vs. su espejo) ==")
    s = analizar_simetria(motor, args.n_simetria, rng, args.salida)
    decir(f"  posiciones analizadas:            {s['n']}")
    decir(f"  correlacion eval vs eval(espejo): {s['correlacion_e_vs_espejo']:+.3f}   (ideal: -1)")
    decir(f"  error relativo |e + e_espejo|:    {s['error_relativo']:.3f}   (ideal: 0)")
    decir(f"  sesgo hacia blancas:              {s['sesgo_hacia_blancas']:+.4f}   (ideal: 0)")
    decir(f"  dif. eval medio turno B - turno N:{s['dif_turno_blancas_menos_negras']:+.4f}")
    decir("  -> peores casos en simetria_peores.csv")
    decir("  Si la correlacion esta lejos de -1 o hay sesgo, prueben aumentar los datos de")
    decir("  entrenamiento con posiciones espejo (board.mirror()) y la etiqueta negada")

    sf = None
    if args.stockfish:
        import chess.engine
        sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    try:
        decir()
        decir(f"== 2. Mineria de errores ({args.partidas} partidas vs. aleatorio, profundidad {args.profundidad}) ==")
        m = minar_errores(motor, args.partidas, args.profundidad, rng, args.max_plies,
                          sf, args.tiempo_sf, args.salida)
    finally:
        if sf is not None:
            sf.quit()
    g, e, p = m["marcador"]
    decir(f"  marcador del bot: {g} ganadas, {e} tablas, {p} perdidas")
    tasa = 100 * m["errores"] / max(m["jugadas_bot"], 1)
    decir(f"  jugadas del bot: {m['jugadas_bot']}  |  jugadas marcadas: {m['errores']} ({tasa:.1f} por cada 100)")
    for mtv, c in sorted(m["por_motivo"].items()):
        decir(f"    {mtv}: {c}")
    decir("  -> posiciones en errores_modelo.csv"
          + (" (con cp_antes y cp_despues de Stockfish)" if sf else " (sin etiquetas; usa --stockfish para agregarlas)"))
    decir("  Las jugadas marcadas son CANDIDATAS: la heuristica es simple y puede equivocarse.")

    with open(os.path.join(args.salida, "resumen_analisis.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


if __name__ == "__main__":
    main()