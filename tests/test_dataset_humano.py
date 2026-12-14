"""
Pruebas de partidas_a_dataset.py: que las filas salgan en el formato de data/chess_pro_782.csv
Ejecutar desde la raiz del proyecto:   python tests/test_dataset_humano.py
Requiere:  pip install chess numpy
"""
import io
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import chess  # noqa: E402
import chess.pgn  # noqa: E402

from motor_ajedrez import codificar  # noqa: E402
from partidas_a_dataset import (CABECERA, K_CP, cp_desde_resultado, fila,  # noqa: E402
                                posiciones_de_partida)


def ok(msg):
    print("OK  ", msg)


def knime(cp):
    """lo mismo que el Math Formula del flujo de KNIME"""
    cp = max(-1500, min(1500, cp))
    return 2 / (1 + math.exp(-K_CP * cp)) - 1


# 1. columnas
assert len(CABECERA) == 784 and CABECERA[0] == "position_id"
assert CABECERA[1] == "P_a1" and CABECERA[2] == "P_b1" and CABECERA[9] == "P_a2" and CABECERA[768] == "k_h8"
assert CABECERA[769] == "cp" and CABECERA[770] == "turn_blancas" and CABECERA[-1] == "ep_disponible"
ok("784 columnas en el orden del dataset (position_id, tablero, cp, reglas)")

# 2. una fila es igual al vector de entrada del modelo
b = chess.Board()
b.push_san("e4")
f = fila(b, 35, 7)
assert len(f) == 784 and f[0] == 7 and f[769] == 35
v = codificar(b)
assert f[1:769] == [int(x) for x in v[:768]] and f[770:] == [int(x) for x in v[768:]]
assert f[770] == 0, "turn_blancas = 0 (juegan negras)"
ok("la fila coincide con codificar() (el vector que recibe la red)")

# 3. etiqueta por resultado: pasa por la formula de KNIME y da resultado * decaimiento^faltan
for res, signo in (("1-0", 1), ("0-1", -1), ("1/2-1/2", 0)):
    for faltan in (0, 10, 40):
        t = knime(cp_desde_resultado(res, faltan, 0.98))
        esperado = signo * 0.98 ** faltan
        assert abs(t - esperado) < 0.02 or abs(t) >= 0.99 and abs(esperado) >= 0.99, (res, faltan, t, esperado)
assert cp_desde_resultado("1-0", 0, 0.98) > 0 > cp_desde_resultado("0-1", 0, 0.98)
assert cp_desde_resultado("1/2-1/2", 5, 0.98) == 0
ok("etiqueta por resultado: la formula de KNIME devuelve resultado * decaimiento^faltan")

# 4. posiciones de una partida: sin terminales y con las jugadas que faltan
rng = random.Random(3)
b = chess.Board()
juego = chess.pgn.Game()
nodo = juego
for _ in range(30):
    if b.is_game_over():
        break
    m = rng.choice(list(b.legal_moves))
    b.push(m)
    nodo = nodo.add_variation(m)
pos = posiciones_de_partida(chess.pgn.read_game(io.StringIO(str(juego))))
n = len(b.move_stack)
assert all(not p.is_game_over() for p, _ in pos)
assert pos[0][1] == n - 1 and pos[-1][1] == (0 if not b.is_game_over() else 1)
ok(f"posiciones de una partida de {n} semijugadas: {len(pos)} sin terminales, con las que faltan")

# 5. espejo: las piezas negras pasan a blancas en la casilla simetrica y cambia el turno
b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
bm = b.mirror()
for tipo in range(1, 7):
    assert {chess.square_mirror(s) for s in b.pieces(tipo, chess.BLACK)} == set(bm.pieces(tipo, chess.WHITE))
assert codificar(b)[768] == 1 and codificar(bm)[768] == 0
ok("la posicion espejada intercambia colores y turno")

print("\nTodas las pruebas pasaron.")