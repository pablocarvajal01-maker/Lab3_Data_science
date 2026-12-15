"""Convierte un modelo .h5 con capas Lambda en uno equivalente sin ellas

- lee los pesos directo del .h5 con h5py, asi funciona en cualquier version de python o tensorflow
- reconstruye la misma arquitectura cortando con Cropping1D en vez de Lambda
- guarda el resultado y, si puede cargar el original, comprueba que predicen igual

uso:
  python src/quitar_lambda.py models/modelo_ajedrez_pro.h5
  python src/quitar_lambda.py models/modelo_ajedrez_pro.h5 --salida models/pro_sin_lambda.h5
"""
import argparse
import os
import sys

import h5py
import numpy as np

N_TABLERO = 768
N_REGLAS = 14
N_ENTRADA = N_TABLERO + N_REGLAS


def leer_pesos(ruta):
    pesos = {}
    with h5py.File(ruta, "r") as f:
        grupo = f["model_weights"]
        for capa in grupo:
            if capa not in grupo[capa]:
                continue  # capas sin pesos
            interno = grupo[capa][capa]
            pesos[capa] = {n.split(":")[0]: interno[n][()] for n in interno}
    return pesos


def construir(keras):
    L = keras.layers
    entrada = keras.Input(shape=(N_ENTRADA,), name="input_1")
    como_secuencia = L.Reshape((N_ENTRADA, 1), name="entrada_3d")(entrada)

    tablero = L.Cropping1D((0, N_REGLAS), name="corte_tablero")(como_secuencia)
    tablero = L.Flatten(name="split_tablero")(tablero)
    x = L.Dense(512, activation="relu", name="tablero_dense_512")(tablero)
    x = L.BatchNormalization(name="tablero_bn_1")(x)
    x = L.Dropout(0.1, name="tablero_dropout_01")(x)
    x = L.Dense(256, activation="relu", name="tablero_dense_256")(x)
    x = L.BatchNormalization(name="tablero_bn_2")(x)

    reglas = L.Cropping1D((N_TABLERO, 0), name="corte_reglas")(como_secuencia)
    reglas = L.Flatten(name="split_reglas")(reglas)
    r = L.Dense(32, activation="relu", name="reglas_dense_32")(reglas)

    z = L.Concatenate(name="concat_ramas")([x, r])
    entra = L.Dense(128, activation="relu", name="residual_dense_128_in")(z)
    sale = L.Dense(128, activation="relu", name="residual_dense_128_out")(entra)
    z = L.Add(name="residual_add")([entra, sale])
    z = L.Dense(64, activation="relu", name="head_dense_64")(z)
    salida = L.Dense(1, activation="tanh", name="output_win_prob")(z)
    return keras.Model(entrada, salida)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modelo")
    ap.add_argument("--salida", help="por defecto <modelo>_sin_lambda.h5 al lado del original")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow import keras

    salida = args.salida or os.path.splitext(args.modelo)[0] + "_sin_lambda.h5"
    pesos = leer_pesos(args.modelo)
    modelo = construir(keras)

    orden = {"kernel": "kernel", "bias": "bias", "gamma": "gamma", "beta": "beta",
             "moving_mean": "moving_mean", "moving_variance": "moving_variance"}
    for capa in modelo.layers:
        if not capa.weights:
            continue
        if capa.name not in pesos:
            sys.exit(f"el .h5 no tiene pesos para la capa {capa.name}, no es la arquitectura esperada")
        datos = pesos[capa.name]
        # cada capa espera sus pesos en su propio orden
        nombres = [w.path.split("/")[-1].split(":")[0] if hasattr(w, "path") else w.name.split("/")[-1].split(":")[0]
                   for w in capa.weights]
        try:
            capa.set_weights([datos[n] for n in nombres])
        except KeyError as e:
            sys.exit(f"capa {capa.name}: falta el peso {e}")
    modelo.compile(optimizer="adam", loss="mean_squared_error")
    modelo.save(salida)
    print("guardado:", salida)

    # comprobacion contra el original
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from motor_ajedrez import cargar_modelo_keras
        original = cargar_modelo_keras(args.modelo)
    except Exception as e:
        print("no pude cargar el original para comparar:", type(e).__name__, e)
        return
    nuevo = keras.models.load_model(salida, compile=False)
    rng = np.random.default_rng(0)
    x = (rng.random((256, N_ENTRADA)) < 0.1).astype("float32")
    dif = float(np.abs(original.predict(x, verbose=0) - nuevo.predict(x, verbose=0)).max())
    lambdas = [c.name for c in nuevo.layers if c.__class__.__name__ == "Lambda"]
    print(f"diferencia maxima entre original y nuevo: {dif:.2e}")
    print("capas Lambda en el nuevo:", lambdas or "ninguna")
    if dif > 1e-5:
        sys.exit("las predicciones no coinciden, no uses este archivo")


if __name__ == "__main__":
    main()