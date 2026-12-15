"""Pruebas de las variables extra, las posiciones hijas y el modelo con extras

  python tests/test_extras.py

Revisa que el tablero reconstruido desde una fila del csv de lo mismo que el original, que las
extras del csv coincidan con las que calcula el motor, que las posiciones hijas sean jugadas
legales y que el modelo para la plataforma (solo capas estandar) prediga igual que el de KNIME
"""
import os
import random
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import chess

from agregar_extras import EXTRAS_DEFECTO, extras_de_fila, tablero_desde_fila
from hijos_a_dataset import cp_terminal, elegir_hijos
from motor_ajedrez import N_BASE, codificar, ordenar_extras, posiciones_aleatorias
from partidas_a_dataset import fila

fallas = 0


def chequeo(nombre, ok, detalle=""):
    global fallas
    print(f"{'OK   ' if ok else 'FALLA'} {nombre}" + (f"  ->  {detalle}" if detalle else ""))
    fallas += 0 if ok else 1


rng = random.Random(3)
nombres = list(ordenar_extras(EXTRAS_DEFECTO.split(",")))
pos = posiciones_aleatorias(300, rng)

# el tablero que sale de una fila es el mismo
iguales = True
for b in pos:
    partes = [str(x) for x in fila(b, 0, 1)]
    r = tablero_desde_fila(partes)
    iguales &= (r.board_fen() == b.board_fen() and r.turn == b.turn and r.castling_rights == b.castling_rights)
chequeo("tablero reconstruido desde una fila = tablero original", iguales)

# las extras del csv son las del motor
maxdif = 0.0
for b in pos:
    partes = [str(x) for x in fila(b, 0, 1)]
    del_csv = np.array([float(x) for x in extras_de_fila(partes, nombres)])
    del_motor = codificar(b, nombres)[N_BASE:]
    maxdif = max(maxdif, float(np.abs(del_csv - del_motor).max()))
chequeo(f"extras del csv = extras del motor ({', '.join(nombres)})", maxdif < 1e-4, f"diferencia maxima {maxdif:.2e}")

# posiciones hijas
azar = random.Random(1)
ok_legal = ok_tope = ok_sin_repetir = True
con_tactica = 0
for b in pos:
    elegidas = elegir_hijos(b, 4, azar)
    ok_legal &= all(m in b.legal_moves for m in elegidas)
    ok_tope &= len(elegidas) <= 4
    ok_sin_repetir &= len(set(elegidas)) == len(elegidas)
    hay_tactica = any(b.is_capture(m) or b.gives_check(m) for m in b.legal_moves)
    if hay_tactica:
        con_tactica += any(b.is_capture(m) or b.gives_check(m) for m in elegidas)
chequeo("las jugadas elegidas son legales", ok_legal)
chequeo("como mucho 4 por posicion y sin repetir", ok_tope and ok_sin_repetir)
chequeo("si hay capturas o jaques, se elige alguno", con_tactica > 0)
mate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
mate.push_san("Qg7")
chequeo("mate de las blancas -> cp positivo", mate.is_checkmate() and cp_terminal(mate) > 0)
ahogado = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
chequeo("tablas (ahogado) -> cp 0", ahogado.is_stalemate() and cp_terminal(ahogado) == 0)

import crear_modelo_extras
from motor_ajedrez import CATALOGO
chequeo("el catalogo de crear_modelo_extras es igual al del motor", crear_modelo_extras.CATALOGO_COPIA == CATALOGO)

# modelo con extras: el de KNIME y el de plataforma predicen igual
try:
    import tensorflow as tf
    from tensorflow import keras
    from quitar_lambda import CAPAS_PLATAFORMA, construir, convertir
except Exception as e:
    print("OMITIDO modelo con extras: no se pudo importar tensorflow", type(e).__name__)
else:
    n_ext = len(nombres)
    modelo = construir(keras, plataforma=False, n_extras=n_ext)
    azar_np = np.random.default_rng(7)
    for capa in modelo.layers:
        nuevos = []
        for w in capa.get_weights():
            nuevos.append((azar_np.normal(0, 0.1, w.shape)).astype("float32"))
        if nuevos and capa.__class__.__name__ == "BatchNormalization":
            n = nuevos[0].shape[0]
            nuevos = [1 + azar_np.normal(0, 0.1, n), azar_np.normal(0, 0.1, n),
                      azar_np.normal(5, 3, n), azar_np.uniform(0.5, 40, n)]  # gamma, beta, media, varianza
            nuevos = [x.astype("float32") for x in nuevos]
        if nuevos:
            capa.set_weights(nuevos)
    with tempfile.TemporaryDirectory() as tmp:
        origen = os.path.join(tmp, "m.h5")
        destino = os.path.join(tmp, "m_plataforma.h5")
        modelo.save(origen)
        dif = convertir(origen, destino, plataforma=True)
        nuevo = keras.models.load_model(destino, compile=False)
        tipos = {c.__class__.__name__ for c in nuevo.layers}
        chequeo(f"modelo de plataforma con {n_ext} extras predice igual que el de KNIME",
                dif is not None and dif < 1e-4, f"diferencia maxima {dif:.2e}" if dif is not None else "")
        chequeo("el modelo de plataforma solo usa capas estandar", tipos <= CAPAS_PLATAFORMA, str(sorted(tipos)))
        chequeo(f"el modelo de plataforma espera {N_BASE + n_ext} entradas",
                nuevo.input_shape[-1] == N_BASE + n_ext, str(nuevo.input_shape))

print(f"\nResumen: {fallas} fallas")
sys.exit(1 if fallas else 0)