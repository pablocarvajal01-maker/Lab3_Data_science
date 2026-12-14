# -*- coding: utf-8 -*-
"""
Rol 2: Arquitectura IA y Pipeline de KNIME
Script auxiliar: src/generar_dummy_test.py

Genera un dataset CSV sintético ligero (`data/test_knime_1000.csv`, ignorado en git)
con 1.000 filas aleatorias y las 783 columnas exactas del contrato de interfaz:
    - 768 columnas de tablero: P_a1 .. k_h8 (12 piezas x 64 casillas, binario 0/1)
    - 14 columnas de reglas/tácticas: regla_1 .. regla_14 (float normalizado)
    - 1 columna objetivo: target_win_prob (float en [-1.0, 1.0])

Su único propósito es validar que todos los nodos del workflow de KNIME
ejecuten en verde sin esperar el dataset definitivo del Rol 1.
"""

import os
import numpy as np
import pandas as pd


# =============================================================================
# Contrato de columnas (783 columnas exactas)
# =============================================================================
PIEZAS = ["P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
COLUMNAS_TABLERO_LETRAS = "abcdefgh"
FILAS_TABLERO_NUMEROS = range(1, 9)  # 1..8

NUM_FILAS = 1000
NUM_REGLAS = 14
SEMILLA = 42

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_CSV_PATH = os.path.join(DATA_DIR, "test_knime_1000.csv")


def obtener_nombres_columnas():
    """
    Devuelve la lista exacta de 783 columnas en el orden oficial del contrato:
      - [0..767]   : P_a1, P_b1, ..., P_h8, N_a1, ..., k_h8  (768 cols)
      - [768..781] : regla_1 .. regla_14                     (14 cols)
      - [782]      : target_win_prob                         (1 col)
    """
    cols_tablero = [
        "{}_{}{}".format(pieza, col, fila)
        for pieza in PIEZAS
        for fila in FILAS_TABLERO_NUMEROS
        for col in COLUMNAS_TABLERO_LETRAS
    ]
    cols_reglas = ["regla_{}".format(i) for i in range(1, NUM_REGLAS + 1)]
    cols_target = ["target_win_prob"]
    return cols_tablero + cols_reglas + cols_target


def generar_tablero_aleatorio(rng, num_filas):
    """
    Genera matrices binarias (num_filas, 768) con posiciones dispersas realistas:
    entre 10 y 32 piezas colocadas en casillas distintas por fila (incluyendo K y k).
    """
    tablero = np.zeros((num_filas, 12 * 64), dtype=np.int8)
    idx_K = PIEZAS.index("K")
    idx_k = PIEZAS.index("k")
    piezas_no_rey = [i for i in range(len(PIEZAS)) if i not in (idx_K, idx_k)]

    for i in range(num_filas):
        n_piezas = int(rng.randint(10, 33))
        casillas = rng.choice(64, size=n_piezas, replace=False)

        # Colocar siempre ambos reyes (K y k)
        tablero[i, idx_K * 64 + casillas[0]] = 1
        tablero[i, idx_k * 64 + casillas[1]] = 1

        # Colocar el resto de piezas aleatoriamente en las casillas elegidas
        otras_piezas = rng.choice(piezas_no_rey, size=n_piezas - 2, replace=True)
        for pieza_idx, sq in zip(otras_piezas, casillas[2:]):
            tablero[i, pieza_idx * 64 + sq] = 1

    return tablero


def generar_csv_prueba(output_path=OUTPUT_CSV_PATH, num_filas=NUM_FILAS, seed=SEMILLA):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rng = np.random.RandomState(seed)

    columnas = obtener_nombres_columnas()
    assert len(columnas) == 783, "Se esperaban 783 columnas, se obtuvieron {}".format(len(columnas))
    assert columnas[0] == "P_a1" and columnas[767] == "k_h8"
    assert columnas[768] == "regla_1" and columnas[781] == "regla_14"
    assert columnas[782] == "target_win_prob"

    # 1. Features de tablero (768 columnas binarias 0/1)
    datos_tablero = generar_tablero_aleatorio(rng, num_filas)

    # 2. Features de reglas y métricas tácticas (14 columnas numéricas normalizadas en [-1, 1])
    datos_reglas = np.round(rng.uniform(-1.0, 1.0, size=(num_filas, NUM_REGLAS)), 4)

    # 3. Variable objetivo target_win_prob en [-1.0, 1.0] (compatible con salida tanh)
    target = np.round(rng.uniform(-1.0, 1.0, size=(num_filas, 1)), 6)

    # Construir DataFrame preservando tipos limpios (int8 para tablero, float para reglas/target)
    df_tablero = pd.DataFrame(datos_tablero, columns=columnas[:768])
    df_reglas = pd.DataFrame(datos_reglas, columns=columnas[768:782])
    df_target = pd.DataFrame(target, columns=[columnas[782]])

    df = pd.concat([df_tablero, df_reglas, df_target], axis=1)
    df.to_csv(output_path, index=False)

    tamano_mb = os.path.getsize(output_path) / (1024.0 * 1024.0)
    print("[OK] CSV de prueba generado en: {}".format(output_path))
    print("     Filas: {} | Columnas: {} ({} -> {}, {} -> {}, {})".format(
        df.shape[0],
        df.shape[1],
        df.columns[0],
        df.columns[767],
        df.columns[768],
        df.columns[781],
        df.columns[782],
    ))
    print("     Rango target_win_prob: [{:.4f}, {:.4f}] | Tamaño: {:.2f} MB".format(
        df["target_win_prob"].min(),
        df["target_win_prob"].max(),
        tamano_mb,
    ))


if __name__ == "__main__":
    generar_csv_prueba()
