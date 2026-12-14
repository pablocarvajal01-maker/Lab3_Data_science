"""
Pruebas del motor 
Ejecutar desde la raiz del proyecto:   python tests/test_motor.py
Requiere:  pip install chess numpy
"""
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import chess  # noqa: E402

from motor_ajedrez import (CATALOGO, N_BASE, Motor, codificar,  # noqa: E402
                           evaluador_material)


def ok(msg):
    print("OK  ", msg)


# 1. Contrato de 782 entrada
ini = chess.Board()
v = codificar(ini)
assert v.shape == (N_BASE,) and v.dtype == np.float32
assert np.all(np.isfinite(v))
assert v[:768].sum() == 32, "la posicion inicial debe tener 32 indicadores de pieza activos"
assert list(v[768:773]) == [1, 1, 1, 1, 1], "turno blancas y 4 derechos de enroque"
assert v[773:].sum() == 0, "sin captura al paso en la posicion inicial"
ok("posicion inicial: 782 entradas, 32 piezas, 4 enroques, turno blancas")

# indices de referencia del orden: P en a2 -> categoria 0, casilla 8 ; K negro en e8 -> categoria 11, casilla 60
assert v[0 * 64 + 8] == 1 and v[5 * 64 + 4] == 1 and v[11 * 64 + 60] == 1 and v[6 * 64 + 48] == 1
ok("orden de categorias y casillas (P..K, p..k; a1..h8)")

# 2. captura al paso 
b = chess.Board()
b.push_san("e4")
assert codificar(b, ep_modo="fen")[773 + 4] == 1 and codificar(b, ep_modo="fen")[781] == 1
assert codificar(b, ep_modo="legal")[781] == 0
b2 = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
assert codificar(b2, ep_modo="legal")[773 + 4] == 1 and codificar(b2)[781] == 1
ok("captura al paso (modo fen y modo legal)")

# 3. Posiciones de una partida aleatoria 
rng = random.Random(1)
b = chess.Board()
for _ in range(80):
    if b.is_game_over():
        break
    b.push(rng.choice(list(b.legal_moves)))
    x = codificar(b, CATALOGO)
    assert x.shape == (N_BASE + len(CATALOGO),) and np.all(np.isfinite(x))
    casillas = x[:768].reshape(12, 64).sum(axis=0)
    assert casillas.max() <= 1, "una casilla con mas de una pieza"
    assert x[:768].sum() == len(b.piece_map())
    assert np.array_equal(x, codificar(chess.Board(b.fen()), CATALOGO)), "el mismo FEN debe dar el mismo vector"
ok("80 posiciones: finitas, una pieza por casilla, suma = piezas del tablero")

# 4. Variables adicionales 
x = codificar(ini, CATALOGO)
extra = dict(zip(CATALOGO, x[N_BASE:]))
assert extra["material_balance"] == 0
assert extra["pieces_white"] == 16 and extra["pieces_black"] == 16
assert extra["pawns_white"] == 8 and extra["pawns_black"] == 8
assert extra["legal_moves"] == 20 and extra["side_in_check"] == 0
assert abs(extra["phase"] - 1.0) < 1e-9
assert extra["attacked_white"] == extra["attacked_black"]
print("     attacked_white inicial =", int(extra["attacked_white"]), "(revisar contra la plataforma)")
# subconjunto y orden: material_balance, legal_moves -> 784 entradas, en el orden del catalogo
x2 = codificar(ini, ["legal_moves", "material_balance"])
assert x2.shape == (784,) and x2[782] == 0 and x2[783] == 20
ok("variables adicionales y su orden en el catalogo")

# 5. Busqueda: alfa-beta == minimax puro 
def minimax_ref(motor, board, depth, ply=0):
    t = motor.valor_terminal(board, ply)
    if t is not None:
        return t
    if depth == 0:
        return motor.ev.evaluar(board)
    vals = []
    for m in list(board.legal_moves):
        board.push(m)
        vals.append(minimax_ref(motor, board, depth - 1, ply + 1))
        board.pop()
    return max(vals) if board.turn == chess.WHITE else min(vals)


posiciones = [
    chess.Board(),
    chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"),
    chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 2 3"),
    chess.Board("8/5pk1/6p1/8/3K4/8/5PP1/8 w - - 0 1"),
]
for pos in posiciones:
    for d in ((1, 2, 3) if len(pos.piece_map()) < 10 else (1, 2)):  # prof. 3 solo en el final (rapido)
        motor = Motor(evaluador_material())
        r = motor.elegir_jugada(pos.copy(), d)
        ref = minimax_ref(Motor(evaluador_material()), pos.copy(), d)
        assert abs(r.puntaje - ref) < 1e-9, (pos.fen(), d, r.puntaje, ref)
ok("alfa-beta da el mismo valor que minimax sin poda (profundidades 1 a 3)")

# 6. Mate en uno 
mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
for d in (1, 2):
    r = Motor(evaluador_material()).elegir_jugada(mate, d)
    assert r.jugada == chess.Move.from_uci("a1a8"), r.jugada
ok("encuentra el mate en una jugada (Ra8#)")

# 7. Partida completa del bot contra un jugador aleatorio 
motor = Motor(evaluador_material())
b = chess.Board()
rng = random.Random(0)
while not b.is_game_over(claim_draw=True) and len(b.move_stack) < 120:
    if b.turn == chess.WHITE:
        b.push(motor.elegir_jugada(b, 2).jugada)
    else:
        b.push(rng.choice(list(b.legal_moves)))
ok(f"partida completa sin errores ({len(b.move_stack)} semijugadas, resultado {b.result(claim_draw=True)})")
print("\nTodas las pruebas pasaron.")