"""Genera filas de entrenamiento con las posiciones que el bot tiene que comparar al jugar

La plataforma prueba cada jugada legal y se queda con la que el modelo evalua mejor, o sea que
lo que importa es evaluar bien las posiciones resultantes de cada jugada (hijas)
Este script toma posiciones de partidas PGN, elige algunas de sus jugadas (capturas y jaques
primero, que es donde se cuelgan piezas) y etiqueta con Stockfish la posicion que queda
Las posiciones donde la partida termina (mate, tablas) se etiquetan sin Stockfish
El csv sale con las mismas 784 columnas, despues se une con los demas y se le agregan los extras

uso:
  python src/hijos_a_dataset.py data_historic_players/pgn/*.pgn --stockfish C:/ruta/stockfish.exe
  python src/hijos_a_dataset.py data/partidas_humano.pgn --stockfish C:/ruta/stockfish.exe --hijos 6 --cada 2
  python src/hijos_a_dataset.py data_historic_players/pgn/*.pgn --stockfish C:/ruta/stockfish.exe --contar

Cada posicion hija cuesta un analisis de Stockfish, el cache (cache_sf.db) lo comparte con
partidas_a_dataset.py asi que las repetidas no se evaluan otra vez
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
import sys

import chess
import chess.pgn

from partidas_a_dataset import (CABECERA, CP_MATE, CP_MAX, RAIZ, etiquetar, fila,
                                posiciones_de_partida)


def elegir_hijos(board: chess.Board, k: int, rng: random.Random) -> list:
    """hasta k jugadas legales, la mitad capturas o jaques si hay, el resto al azar"""
    movs = list(board.legal_moves)
    tacticas = [m for m in movs if board.is_capture(m) or board.gives_check(m)]
    marcadas = set(tacticas)
    calmas = [m for m in movs if m not in marcadas]
    rng.shuffle(tacticas)
    rng.shuffle(calmas)
    n_t = min(len(tacticas), (k + 1) // 2)
    elegidas = tacticas[:n_t] + calmas[:k - n_t]
    if len(elegidas) < k:  # si no alcanzan las calmas se completa con tacticas
        elegidas += tacticas[n_t:n_t + k - len(elegidas)]
    return elegidas


def cp_terminal(hijo: chess.Board) -> int:
    """cp (desde las blancas) de una posicion donde la partida ya termino"""
    if hijo.is_checkmate():
        return -CP_MATE if hijo.turn == chess.WHITE else CP_MATE  # al que le toca es el mateado
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn", nargs="+")
    ap.add_argument("--stockfish", required=True, help="ruta a Stockfish")
    ap.add_argument("--profundidad", type=int, default=10)
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--hijos", type=int, default=4, help="jugadas elegidas por posicion")
    ap.add_argument("--cada", type=int, default=3, help="usa una de cada N posiciones de la partida")
    ap.add_argument("--max-padres", type=int, default=0, help="tope de posiciones de origen (0 = sin tope)")
    ap.add_argument("--con-padres", action="store_true", help="agrega tambien las posiciones de origen")
    ap.add_argument("--espejo", action="store_true", help="agrega cada posicion espejada (cp negado)")
    ap.add_argument("--ep-modo", choices=["legal", "fen"], default="legal")
    ap.add_argument("--contar", action="store_true", help="solo cuenta cuanto habria que analizar y termina")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--salida", default=os.path.join(RAIZ, "data", "chess_hijos.csv"))
    ap.add_argument("--id-inicial", type=int, default=3_000_000)
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    rng = random.Random(args.semilla)

    rutas = []  # cmd de Windows no expande los comodines (*.pgn), se hace aqui
    for patron in args.pgn:
        rutas += sorted(glob.glob(patron)) or [patron]
    print(f"archivos PGN: {len(rutas)}")

    padres = {}  # epd -> tablero, sin repetir posiciones
    for ruta in rutas:
        with open(ruta, encoding="utf-8", errors="replace") as f:
            while True:
                juego = chess.pgn.read_game(f)
                if juego is None:
                    break
                for i, (b, _) in enumerate(posiciones_de_partida(juego)):
                    if i % args.cada == 0:
                        padres.setdefault(b.epd(), b)
                if args.max_padres and len(padres) >= args.max_padres:
                    break
        if args.max_padres and len(padres) >= args.max_padres:
            break
    lista = list(padres.values())
    if args.max_padres:
        lista = lista[:args.max_padres]
    print(f"posiciones de origen: {len(lista)}")

    vistas = {}       # epd -> [tablero, [cp]] para etiquetar con Stockfish
    terminales = {}   # epd -> (tablero, cp), no necesitan Stockfish
    for b in lista:
        if args.con_padres:
            vistas.setdefault(b.epd(), [b, []])
        for m in elegir_hijos(b, args.hijos, rng):
            h = b.copy(stack=False)
            h.push(m)
            if h.is_game_over(claim_draw=False):
                terminales.setdefault(h.epd(), (h, cp_terminal(h)))
            else:
                vistas.setdefault(h.epd(), [h, []])
    print(f"posiciones hijas a etiquetar: {len(vistas)}  |  terminales: {len(terminales)}")
    if not vistas and not terminales:
        sys.exit("No hay posiciones para convertir")
    if args.contar:
        from partidas_a_dataset import abrir_cache
        db = abrir_cache()
        en_cache = sum(1 for epd in vistas
                       if db.execute("SELECT 1 FROM ev WHERE pos = ?", (f"{epd} d{args.profundidad}",)).fetchone())
        pendientes = len(vistas) - en_cache
        print(f"en cache: {en_cache}  |  por analizar: {pendientes}")
        print(f"a unas 20 por segundo (lo que se midio con 7 procesos): {pendientes / 20 / 3600:.1f} horas")
        return

    if vistas:
        etiquetar(vistas, args.stockfish, args.profundidad, args.procesos)
    pares = [(b, int(round(sum(cps) / len(cps)))) for b, cps in vistas.values()] + list(terminales.values())
    if not pares:
        sys.exit("Stockfish no pudo evaluar ninguna posicion, revisa la ruta o el motor")
    if args.espejo:
        conocidas = {b.epd() for b, _ in pares}
        for b, cp in list(pares):
            bm = b.mirror()
            if bm.epd() not in conocidas:
                pares.append((bm, -cp))

    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    pid = args.id_inicial
    with open(args.salida, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CABECERA)
        for b, cp in pares:
            w.writerow(fila(b, cp, pid, args.ep_modo))
            pid += 1
    cps = [cp for _, cp in pares]
    print(f"filas escritas: {len(pares)}  ->  {args.salida}")
    print(f"cp: min {min(cps)}  max {max(cps)}  (KNIME lo recorta a +-{CP_MAX})")


if __name__ == "__main__":
    main()