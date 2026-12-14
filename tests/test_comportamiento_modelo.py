"""
Pruebas de comportamiento del modelo (no necesitan Stockfish, aunque pueden usarlo)

  A. Sanidad de material: quitar una dama/torre al negro debe evaluarse mejor
     para las blancas que quitarsela a las blancas (misma posicion base)
  B. Simetria de espejo: eval(posicion) ~ -eval(espejo)
  C. Ordenamiento de jugadas: dadas varias jugadas candidatas, el orden que da
     el modelo (mirando un movimiento adelante, como la Liga) debe coincidir con
     una referencia. Por defecto la referencia es el material tras la jugada y la
     mejor respuesta del rival (solo mide tacticas simples). Con --stockfish usa
     las evaluaciones del motor (fuera de la partida, permitido por la guia)

    python tests/test_comportamiento_modelo.py --modelo modelo.h5
    python tests/test_comportamiento_modelo.py --modelo material            # probar el script
    python tests/test_comportamiento_modelo.py --modelo modelo.h5 --stockfish C:/ruta/stockfish.exe

Los umbrales son orientativos y se pueden cambiar por argumento
"""
import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import chess  # noqa: E402

from motor_ajedrez import (VALOR_PIEZA, cargar_motor,  # noqa: E402
                           posiciones_aleatorias)

resultados = []


def chequeo(nombre, ok, detalle=""):
    print(f"{'OK   ' if ok else 'FALLA'} {nombre}" + (f"  ->  {detalle}" if detalle else ""))
    resultados.append(ok)


def evaluar_tableros(motor, boards):
    ev = motor.ev
    X = np.stack([ev.fila(b) for b in boards])
    return np.asarray(ev.predecir(X), dtype=np.float64).reshape(-1)


# A. Sanidad de material
def quitar_pieza(board, color, tipo):
    casillas = list(board.pieces(tipo, color))
    if not casillas:
        return None
    b = board.copy(stack=False)
    b.remove_piece_at(casillas[0])
    b.castling_rights = b.clean_castling_rights()
    return b if b.is_valid() else None


def prueba_material(motor, rng, n, umbral):
    for tipo, nombre in ((chess.QUEEN, "dama"), (chess.ROOK, "torre")):
        sin_negra, sin_blanca = [], []
        for b in posiciones_aleatorias(n * 3, rng, 2, 40):
            a = quitar_pieza(b, chess.BLACK, tipo)   # las blancas quedan con ventaja
            c = quitar_pieza(b, chess.WHITE, tipo)   # las negras quedan con ventaja
            if a is not None and c is not None:
                sin_negra.append(a)
                sin_blanca.append(c)
            if len(sin_negra) >= n:
                break
        if len(sin_negra) < 20:
            print(f"      (pocas posiciones validas para {nombre}: {len(sin_negra)}; se omite)")
            continue
        e_a = evaluar_tableros(motor, sin_negra)
        e_c = evaluar_tableros(motor, sin_blanca)
        frac = float(np.mean(e_a > e_c))
        chequeo(f"A. quitar {nombre} al negro > quitar {nombre} al blanco (en >= {umbral:.0%})",
                frac >= umbral, f"{frac:.1%} de {len(sin_negra)} posiciones")


# B. Simetria
def prueba_simetria(motor, rng, n, umbral_corr):
    pos = posiciones_aleatorias(n, rng)
    e = evaluar_tableros(motor, pos)
    em = evaluar_tableros(motor, [b.mirror() for b in pos])
    if np.std(e) == 0 or np.std(em) == 0:
        chequeo("B. simetria de espejo", False, "la salida es constante")
        return
    corr = float(np.corrcoef(e, em)[0, 1])
    rel = float(np.mean(np.abs(e + em)) / max(np.mean(np.abs(e)), 1e-12))
    chequeo(f"B. correlacion eval vs espejo <= {umbral_corr}", corr <= umbral_corr,
            f"correlacion {corr:+.3f} (ideal -1), error relativo {rel:.3f} (ideal 0)")


# C. Ordenamiento de jugadas
def material_blancas(board):
    return sum(
        VALOR_PIEZA[t] * (len(board.pieces(t, chess.WHITE)) - len(board.pieces(t, chess.BLACK)))
        for t in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )


def ref_material(motor, board, m):
    """Material (desde blancas) tras `m` y la mejor respuesta del rival"""
    board.push(m)
    t = motor.valor_terminal(board, 1)
    if t is not None:
        board.pop()
        return t
    mover_blancas = board.turn == chess.WHITE
    mejor = None
    for r in list(board.legal_moves):
        board.push(r)
        v = -motor.mate + 2 if (board.is_checkmate() and board.turn == chess.WHITE) else \
            (motor.mate - 2 if board.is_checkmate() else material_blancas(board))
        board.pop()
        if mejor is None or (v > mejor if mover_blancas else v < mejor):
            mejor = v
    board.pop()
    return float(mejor)


def ref_stockfish(motor, sf, board, m, profundidad):
    import chess.engine

    board.push(m)
    t = motor.valor_terminal(board, 1)
    if t is not None:
        board.pop()
        return t
    info = sf.analyse(board, chess.engine.Limit(depth=profundidad))
    board.pop()
    return float(info["score"].white().score(mate_score=100_000))


def prueba_ordenamiento(motor, rng, n, umbral, sf, prof_sf):
    pos = posiciones_aleatorias(n, rng, 6, 70)
    acierto_pares = total_pares = 0.0
    top1 = top1_azar = 0.0
    usadas = 0
    for b in pos:
        movs = list(b.legal_moves)
        hijos = motor._hijos_evaluados(b, movs, 0)        # lo que hace la Liga (1 jugada adelante)
        modelo_v = np.array([v for _, v in hijos])
        if sf is None:
            ref = np.array([ref_material(motor, b, m) for m in movs])
        else:
            ref = np.array([ref_stockfish(motor, sf, b, m, prof_sf) for m in movs])
        s = 1.0 if b.turn == chess.WHITE else -1.0
        dm = np.sign(modelo_v[:, None] - modelo_v[None, :])
        dr = np.sign(ref[:, None] - ref[None, :])
        mascara = np.triu(dr != 0, 1)
        if not mascara.any():
            continue  # todas las jugadas valen lo mismo para la referencia
        prod = (dm * dr)[mascara]
        acierto_pares += float(np.sum(prod > 0) + 0.5 * np.sum(prod == 0))
        total_pares += float(mascara.sum())
        mejor_ref = np.max(s * ref)
        elegida = int(np.argmax(s * modelo_v))
        top1 += float(s * ref[elegida] == mejor_ref)
        top1_azar += float(np.mean(s * ref == mejor_ref))
        usadas += 1
    if usadas == 0 or total_pares == 0:
        chequeo("C. ordenamiento de jugadas", False, "no hubo posiciones con jugadas distinguibles")
        return
    acc = acierto_pares / total_pares
    nombre_ref = "material a 2 semijugadas" if sf is None else f"Stockfish prof. {prof_sf}"
    print(f"      referencia: {nombre_ref}; {usadas} posiciones, {int(total_pares)} pares distinguibles")
    print(f"      coincidencia con la mejor jugada de la referencia: {top1 / usadas:.1%} "
          f"(elegir al azar daria {top1_azar / usadas:.1%})")
    chequeo(f"C. pares de jugadas ordenados correctamente >= {umbral:.0%} (azar = 50%)",
            acc >= umbral, f"{acc:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="material", help="ruta al .h5 o 'material'")
    ap.add_argument("--extras", default="")
    ap.add_argument("--ep-modo", choices=["legal", "fen"], default="legal")
    ap.add_argument("--n", type=int, default=200, help="posiciones por prueba")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--umbral-material", type=float, default=0.90)
    ap.add_argument("--umbral-simetria", type=float, default=-0.90)
    ap.add_argument("--umbral-orden", type=float, default=0.60)
    ap.add_argument("--stockfish", default=None, help="ruta a Stockfish (referencia mas fuerte para C)")
    ap.add_argument("--prof-sf", type=int, default=8)
    args = ap.parse_args()

    extras = [t.strip() for t in args.extras.split(",") if t.strip()]
    try:
        motor = cargar_motor(args.modelo, extras, args.ep_modo)
    except ValueError as err:
        sys.exit(f"Error: {err}")
    rng = random.Random(args.semilla)

    prueba_material(motor, rng, args.n, args.umbral_material)
    prueba_simetria(motor, rng, args.n, args.umbral_simetria)

    sf = None
    if args.stockfish:
        import chess.engine
        sf = chess.engine.SimpleEngine.popen_uci(args.stockfish)
    try:
        n_orden = args.n if sf is None else min(args.n, 40)  # Stockfish es lento: ~30 analisis por posicion
        prueba_ordenamiento(motor, rng, n_orden, args.umbral_orden, sf, args.prof_sf)
    finally:
        if sf is not None:
            sf.quit()

    fallas = resultados.count(False)
    print(f"\nResumen: {len(resultados) - fallas} pruebas OK, {fallas} con falla.")
    sys.exit(1 if fallas else 0)


if __name__ == "__main__":
    main()