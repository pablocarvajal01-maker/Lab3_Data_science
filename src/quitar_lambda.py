"""Convierte un modelo .h5 con capas Lambda en uno equivalente sin ellas

- lee los pesos directo del .h5 con h5py, asi funciona en cualquier version de python o tensorflow
- reconstruye la misma arquitectura cortando con Cropping1D en vez de Lambda
- con --plataforma no usa ni Lambda ni Cropping1D, solo capas estandar
  (las dos primeras Dense reciben todas las entradas y los pesos de las columnas que no usan son 0)
- si el modelo tiene rama de variables extra (extras_bn y extras_dense_16), con --plataforma
  la normalizacion se funde dentro de la Dense para que siga siendo una capa estandar
- guarda el resultado y, si puede cargar el original, comprueba que predicen igual

uso:
  python src/quitar_lambda.py models/modelo_ajedrez_pro.h5
  python src/quitar_lambda.py models/modelo_ajedrez_pro.h5 --plataforma
  python src/quitar_lambda.py models/modelo_ajedrez_pro.h5 --salida models/pro_sin_lambda.h5
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np

N_TABLERO = 768
N_REGLAS = 14
N_BASE = N_TABLERO + N_REGLAS  # 782
N_ENTRADA = N_BASE  # compatibilidad con versiones anteriores
CAPAS_PLATAFORMA = {"InputLayer", "Dense", "BatchNormalization", "Dropout", "Concatenate", "Add"}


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


def leer_epsilon(ruta, capa, defecto=1e-3):
    with h5py.File(ruta, "r") as f:
        for l in json.loads(f.attrs["model_config"])["config"]["layers"]:
            if l["config"].get("name") == capa:
                return float(l["config"].get("epsilon", defecto))
    return defecto


def nombre_peso(w):
    # distintas versiones de keras guardan el nombre en .path o en .name
    n = w.path if hasattr(w, "path") else w.name
    return n.split("/")[-1].split(":")[0]


def construir(keras, plataforma=False, n_extras=0):
    L = keras.layers
    n = N_BASE + n_extras
    entrada = keras.Input(shape=(n,), name="input_1")
    if plataforma:
        tablero = reglas = extras = entrada
    else:
        como_secuencia = L.Reshape((n, 1), name="entrada_3d")(entrada)
        tablero = L.Cropping1D((0, n - N_TABLERO), name="corte_tablero")(como_secuencia)
        tablero = L.Flatten(name="split_tablero")(tablero)
        reglas = L.Cropping1D((N_TABLERO, n - N_BASE), name="corte_reglas")(como_secuencia)
        reglas = L.Flatten(name="split_reglas")(reglas)
        extras = None
        if n_extras:
            extras = L.Cropping1D((N_BASE, 0), name="corte_extras")(como_secuencia)
            extras = L.Flatten(name="split_extras")(extras)

    x = L.Dense(512, activation="relu", name="tablero_dense_512")(tablero)
    x = L.BatchNormalization(name="tablero_bn_1")(x)
    x = L.Dropout(0.1, name="tablero_dropout_01")(x)
    x = L.Dense(256, activation="relu", name="tablero_dense_256")(x)
    x = L.BatchNormalization(name="tablero_bn_2")(x)

    r = L.Dense(32, activation="relu", name="reglas_dense_32")(reglas)
    ramas = [x, r]
    if n_extras:
        e = extras
        if not plataforma:
            e = L.BatchNormalization(name="extras_bn")(e)  # los conteos de casillas no vienen escalados
        ramas.append(L.Dense(16, activation="relu", name="extras_dense_16")(e))

    z = L.Concatenate(name="concat_ramas")(ramas)
    entra = L.Dense(128, activation="relu", name="residual_dense_128_in")(z)
    sale = L.Dense(128, activation="relu", name="residual_dense_128_out")(entra)
    z = L.Add(name="residual_add")([entra, sale])
    z = L.Dense(64, activation="relu", name="head_dense_64")(z)
    salida = L.Dense(1, activation="tanh", name="output_win_prob")(z)
    return keras.Model(entrada, salida)


def ceros(filas, columnas, como):
    return np.zeros((filas, columnas), como.dtype)


def pesos_para_plataforma(pesos, n_extras, epsilon_extras):
    """alarga los kernels de las ramas para que lean el vector completo, funde la normalizacion de extras"""
    n = N_BASE + n_extras
    p = {k: dict(v) for k, v in pesos.items()}
    k = pesos["tablero_dense_512"]["kernel"]
    p["tablero_dense_512"]["kernel"] = np.vstack([k, ceros(n - N_TABLERO, k.shape[1], k)])
    k = pesos["reglas_dense_32"]["kernel"]
    p["reglas_dense_32"]["kernel"] = np.vstack([ceros(N_TABLERO, k.shape[1], k), k, ceros(n_extras, k.shape[1], k)])
    if n_extras:
        bn = pesos["extras_bn"]
        w = pesos["extras_dense_16"]["kernel"]
        b = pesos["extras_dense_16"]["bias"]
        s = bn["gamma"] / np.sqrt(bn["moving_variance"] + epsilon_extras)  # y = s*x + t
        t = bn["beta"] - bn["moving_mean"] * s
        p["extras_dense_16"] = {
            "kernel": np.vstack([ceros(N_BASE, w.shape[1], w), (s[:, None] * w).astype(w.dtype)]),
            "bias": (b + t @ w).astype(b.dtype),
        }
    return p


def convertir(ruta, salida, plataforma=False, verificar=True):
    """guarda el modelo sin Lambda, devuelve la diferencia maxima con el original (None si no se pudo comparar)"""
    from tensorflow import keras

    pesos = leer_pesos(ruta)
    if pesos["tablero_dense_512"]["kernel"].shape[0] != N_TABLERO:
        sys.exit("Este modelo ya es de plataforma (sus capas leen todas las entradas), usa el original")
    n_extras = int(pesos["extras_bn"]["gamma"].shape[0]) if "extras_bn" in pesos else 0
    eps = leer_epsilon(ruta, "extras_bn") if n_extras else 0.0
    if plataforma:
        pesos = pesos_para_plataforma(pesos, n_extras, eps)
    modelo = construir(keras, plataforma, n_extras)

    for capa in modelo.layers:
        if not capa.weights:
            continue
        if capa.name not in pesos:
            sys.exit(f"el .h5 no tiene pesos para la capa {capa.name}, no es la arquitectura esperada")
        datos = pesos[capa.name]
        try:
            capa.set_weights([datos[nombre_peso(w)] for w in capa.weights])  # cada capa en su propio orden
        except KeyError as e:
            sys.exit(f"capa {capa.name}: falta el peso {e}")
    modelo.compile(optimizer="adam", loss="mean_squared_error")
    modelo.save(salida)
    print("guardado:", salida)
    if n_extras:
        print(f"variables extra: {n_extras}  (la plataforma las envia despues de las 782 base)")

    if not verificar:
        return None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from motor_ajedrez import cargar_modelo_keras
        original = cargar_modelo_keras(ruta)
    except Exception as e:
        print("no pude cargar el original para comparar:", type(e).__name__, e)
        return None
    nuevo = keras.models.load_model(salida, compile=False)
    rng = np.random.default_rng(0)
    x = (rng.random((256, N_BASE + n_extras)) < 0.1).astype("float32")
    if n_extras:
        x[:, N_BASE:] = rng.random((256, n_extras)) * 30  # escalas parecidas a las reales (conteos de casillas)
    dif = float(np.abs(original.predict(x, verbose=0) - nuevo.predict(x, verbose=0)).max())
    tipos = sorted({c.__class__.__name__ for c in nuevo.layers})
    print(f"diferencia maxima entre original y nuevo: {dif:.2e}")
    print("capas Lambda en el nuevo:", [c.name for c in nuevo.layers if c.__class__.__name__ == "Lambda"] or "ninguna")
    print("tipos de capa:", tipos)
    return dif


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modelo")
    ap.add_argument("--salida", help="por defecto <modelo>_sin_lambda.h5 al lado del original")
    ap.add_argument("--plataforma", action="store_true",
                    help="solo capas estandar (sin Lambda ni Cropping1D), por defecto <modelo>_plataforma.h5")
    args = ap.parse_args()

    sufijo = "_plataforma" if args.plataforma else "_sin_lambda"
    salida = args.salida or os.path.splitext(args.modelo)[0] + sufijo + ".h5"
    dif = convertir(args.modelo, salida, args.plataforma)
    if dif is not None and dif > 1e-4:
        sys.exit("las predicciones no coinciden, no uses este archivo")


if __name__ == "__main__":
    main()