#!/usr/bin/env python3
"""
partidas_a_dataset.py

Convierte partidas guardadas (PGN) en filas de entrenamiento con el mismo formato
de data/chess_pro_782.csv, para sumarlas al dataset y reentrenar en KNIME
Sirve para las partidas contra humanos (jugar_consola.py las guarda en
data/partidas_humano.pgn) y tambien para las de torneo (opcion --pgn)

Columnas: position_id, 768 de tablero (P_a1..k_h8), cp, turn_blancas, castle_K,
castle_Q, castle_k, castle_q, ep_a..ep_h, ep_disponible
cp es la evaluacion en centipeones desde las blancas, el nodo Math Formula de KNIME
la pasa a [-1, 1] con 2/(1+exp(-0.00368208*cp))-1 (cp recortado a +-1500)

Etiquetas:
  con --stockfish: cp de Stockfish para cada posicion (igual que el dataset original)
  sin --stockfish: se usa el resultado de la partida, el cp equivale a
                   resultado * decaimiento^(semijugadas que faltan), asi las
                   posiciones lejos del final pesan menos (las partidas
                   abandonadas, con resultado *, se saltan)

Ejemplos:
  python src/partidas_a_dataset.py data/partidas_humano.pgn --stockfish C:/ruta/stockfish.exe
  python src/partidas_a_dataset.py data/partidas_humano.pgn --espejo --salida data/chess_humano.csv
  python src/partidas_a_dataset.py data/partidas_humano.pgn --stockfish C:/ruta/stockfish.exe --anexar data/chess_pro_782.csv

Con --anexar las filas se agregan al final de ese CSV (hagan una copia antes)
Sin --anexar se crea un CSV aparte, que en KNIME se une con un nodo Concatenate
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import signal
import sqlite3
import sys
import time

import chess
import chess.engine
import chess.pgn

from motor_ajedrez import codificar

K_CP = 0.00368208   # misma constante del Math Formula de KNIME
CP_MAX = 1500       # el Math Formula recorta cp a +-1500
CP_MATE = 10_000    # cp que se asigna a un mate (igual que en analizar_modelo)

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

COLS_TABLERO = [f"{p}_{c}{r}" for p in "PNBRQKpnbrqk" for r in range(1, 9) for c in "abcdefgh"]
COLS_REGLAS = (["turn_blancas", "castle_K", "castle_Q", "castle_k", "castle_q"]
               + [f"ep_{c}" for c in "abcdefgh"] + ["ep_disponible"])
CABECERA = ["position_id"] + COLS_TABLERO + ["cp"] + COLS_REGLAS  # 784 columnas


# Etiquetas
def cp_desde_resultado(resultado: str, faltan: int, decaimiento: float) -> int:
    """cp equivalente al resultado de la partida, recortado como hace KNIME"""
    base = {"1-0": 1.0, "0-1": -1.0}.get(resultado, 0.0)
    t = max(-0.999, min(0.999, base * decaimiento ** faltan))
    cp = 2 * math.atanh(t) / K_CP  # inversa de 2/(1+exp(-K*cp))-1
    return int(round(max(-CP_MAX, min(CP_MAX, cp))))


# cache en disco pa no perder avance, si se cae corre el mismo comando y sigue
def abrir_cache() -> sqlite3.Connection:
    db = sqlite3.connect(os.path.join(RAIZ, "cache_sf.db"), isolation_level=None)
    db.execute("PRAGMA synchronous=OFF")  # escribe mas rapido
    db.execute("CREATE TABLE IF NOT EXISTS ev (pos TEXT PRIMARY KEY, cp INTEGER)")
    return db


# cada proceso tiene su propio Stockfish
_sf = None
_ruta_sf = None
_profundidad = None
TOPE_SEG = 10  # corte de seguridad pa que no se quede pegado


def abrir_stockfish(ruta: str) -> chess.engine.SimpleEngine:
    # setpgrp evita que el Ctrl+C le llegue directo al motor
    sf = chess.engine.SimpleEngine.popen_uci(ruta, timeout=60, setpgrp=True)
    sf.configure({"Threads": 1})  # un hilo por motor, el paralelo lo dan los procesos
    return sf


def iniciar_proceso(ruta: str, profundidad: int) -> None:
    global _sf, _ruta_sf, _profundidad
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # el Ctrl+C lo maneja el principal
    _ruta_sf, _profundidad = ruta, profundidad
    _sf = abrir_stockfish(ruta)


def cp_stockfish(tarea):
    global _sf
    epd, board = tarea
    limite = chess.engine.Limit(depth=_profundidad, time=TOPE_SEG)
    try:
        info = _sf.analyse(board, limite)
    except (TimeoutError, chess.engine.EngineError):
        # si el motor falla se abre otro y se reintenta una vez
        _sf.close()
        _sf = abrir_stockfish(_ruta_sf)
        info = _sf.analyse(board, limite)
    return epd, int(info["score"].white().score(mate_score=CP_MATE))


def etiquetar(vistas: dict, ruta: str, profundidad: int, procesos: int) -> None:
    """pone el cp de Stockfish en cada posicion, usando el cache y varios procesos"""
    db = abrir_cache()
    pendientes = []
    for epd, reg in vistas.items():
        guardado = db.execute("SELECT cp FROM ev WHERE pos = ?", (f"{epd} d{profundidad}",)).fetchone()
        if guardado:
            reg[1] = [guardado[0]]
        else:
            pendientes.append((epd, reg[0]))
    print(f"en cache: {len(vistas) - len(pendientes)}  |  por evaluar: {len(pendientes)}  |  procesos: {procesos}")
    if pendientes:
        abrir_stockfish(ruta).quit()  # falla al tiro si la ruta esta mala
        t0 = time.perf_counter()
        with mp.Pool(procesos, iniciar_proceso, (ruta, profundidad)) as pool:
            resultados = pool.imap_unordered(cp_stockfish, pendientes, chunksize=20)
            for i, (epd, cp) in enumerate(resultados, start=1):
                vistas[epd][1] = [cp]
                db.execute("INSERT OR REPLACE INTO ev VALUES (?, ?)", (f"{epd} d{profundidad}", cp))
                if i % 500 == 0:
                    faltan = (time.perf_counter() - t0) / i * (len(pendientes) - i)
                    print(f"  etiquetadas {i}/{len(pendientes)}  |  quedan aprox {faltan / 60:.0f} min")
    db.close()


# Filas del CSV
def fila(board: chess.Board, cp: int, pid: int, ep_modo: str = "legal") -> list:
    v = codificar(board, (), ep_modo)
    return [pid] + [int(x) for x in v[:768]] + [cp] + [int(x) for x in v[768:782]]


def posiciones_de_partida(juego):
    """(tablero, semijugadas que faltan) despues de cada jugada, sin posiciones terminales"""
    board = juego.board()
    jugadas = list(juego.mainline_moves())
    salida = []
    for i, m in enumerate(jugadas, start=1):
        board.push(m)
        if board.is_game_over(claim_draw=False):
            break
        salida.append((board.copy(stack=False), len(jugadas) - i))
    return salida


def ultimo_id(ruta: str) -> int:
    """position_id de la ultima fila de un CSV (lee solo el final del archivo)"""
    with open(ruta, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 8192))
        lineas = [l for l in f.read().decode("utf-8", errors="replace").splitlines() if l.strip()]
    return int(lineas[-1].split(",")[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="Convierte partidas PGN en filas de entrenamiento")
    ap.add_argument("pgn", nargs="+", help="uno o mas archivos PGN")
    ap.add_argument("--stockfish", default=None, help="ruta a Stockfish para etiquetar con cp")
    ap.add_argument("--profundidad", type=int, default=10, help="profundidad de Stockfish")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                    help="cuantos Stockfish en paralelo")
    ap.add_argument("--decaimiento", type=float, default=0.98, help="solo sin Stockfish")
    ap.add_argument("--espejo", action="store_true", help="agrega tambien cada posicion espejada (cp negado)")
    ap.add_argument("--ep-modo", choices=["legal", "fen"], default="legal")
    ap.add_argument("--salida", default=os.path.join(RAIZ, "data", "entrenamiento_humano.csv"))
    ap.add_argument("--anexar", default=None, help="CSV al que agregar las filas (en vez de crear --salida)")
    ap.add_argument("--id-inicial", type=int, default=2_000_000, help="position_id de la primera fila nueva")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    vistas = {}  # epd -> [tablero, [cp de cada aparicion]]
    n_partidas = n_saltadas = 0
    for ruta in args.pgn:
        with open(ruta, encoding="utf-8") as f:
            while True:
                juego = chess.pgn.read_game(f)
                if juego is None:
                    break
                resultado = juego.headers.get("Result", "*")
                posiciones = posiciones_de_partida(juego)
                if not posiciones or (args.stockfish is None and resultado not in ("1-0", "0-1", "1/2-1/2")):
                    n_saltadas += 1
                    continue
                n_partidas += 1
                for b, faltan in posiciones:
                    reg = vistas.setdefault(b.epd(), [b, []])
                    if args.stockfish is None:
                        reg[1].append(cp_desde_resultado(resultado, faltan, args.decaimiento))
    print(f"partidas usadas: {n_partidas}  |  saltadas: {n_saltadas}  |  posiciones distintas: {len(vistas)}")
    if not vistas:
        sys.exit("No hay posiciones para convertir")

    if args.stockfish:
        etiquetar(vistas, args.stockfish, args.profundidad, args.procesos)

    pares = [(b, int(round(sum(cps) / len(cps)))) for b, cps in vistas.values()]
    if args.espejo:
        for b, cp in list(pares):
            bm = b.mirror()
            if bm.epd() not in vistas:
                pares.append((bm, -cp))

    destino = args.anexar or args.salida
    if args.anexar:
        with open(destino, encoding="utf-8", newline="") as f:
            cab = next(csv.reader(f))
        if cab != CABECERA:
            sys.exit(f"{destino} no tiene las columnas esperadas ({len(cab)} columnas, se esperaban {len(CABECERA)})")
        pid = ultimo_id(destino) + 1
        with open(destino, "rb") as f:
            f.seek(-1, os.SEEK_END)
            termina_en_salto = f.read(1) == b"\n"
        modo = "a"
    else:
        os.makedirs(os.path.dirname(os.path.abspath(destino)), exist_ok=True)
        pid = args.id_inicial
        termina_en_salto = True
        modo = "w"

    with open(destino, modo, encoding="utf-8", newline="") as f:
        if not termina_en_salto:
            f.write("\n")
        w = csv.writer(f, lineterminator="\n")
        if modo == "w":
            w.writerow(CABECERA)
        for b, cp in pares:
            w.writerow(fila(b, cp, pid, args.ep_modo))
            pid += 1
    print(f"filas escritas: {len(pares)}  ->  {destino}")
    cp_vals = [cp for _, cp in pares]
    print(f"cp: min {min(cp_vals)}  max {max(cp_vals)}  (KNIME lo recorta a +-{CP_MAX})")


if __name__ == "__main__":
    main()