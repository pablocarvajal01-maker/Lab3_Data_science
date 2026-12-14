# -*- coding: utf-8 -*-
"""
Rol 2: Arquitectura IA y Pipeline de KNIME
Script: src/2_crear_modelo_pro.py

Crea la arquitectura de red neuronal profunda (estilo NNUE + rama de reglas +
bloque residual) en Keras, lista para ser cargada y entrenada en KNIME
Analytics Platform mediante el nodo `Keras Network Reader`.

Salida:
    models/modelo_ajedrez_pro.h5  (modelo base sin entrenar)
"""

import inspect
import os
import sys

# Compatibilidad automática con el entorno KNIME Keras (py3_knime_dl: Keras 2.2.4)
# y con entornos modernos de TensorFlow 2.x (tf.keras).
try:
    import keras
    from keras import backend as K
    from keras.layers import (
        Add,
        BatchNormalization,
        Concatenate,
        Dense,
        Dropout,
        Input,
        Lambda,
    )
    from keras.models import Model
    from keras.optimizers import Adam

    KERAS_BACKEND_NAME = "keras {}".format(keras.__version__)
    USING_STANDALONE_KERAS = True
except ImportError:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import backend as K
    from tensorflow.keras.layers import (
        Add,
        BatchNormalization,
        Concatenate,
        Dense,
        Dropout,
        Input,
        Lambda,
    )
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    KERAS_BACKEND_NAME = "tf.keras {}".format(tf.__version__)
    USING_STANDALONE_KERAS = False


# =============================================================================
# Constantes de la arquitectura (Contrato de interfaz)
# =============================================================================
NUM_FEATURES_TABLERO = 768   # 12 piezas (P,N,B,R,Q,K,p,n,b,r,q,k) x 64 casillas (a1..h8)
NUM_FEATURES_REGLAS = 14     # Reglas y métricas tácticas del ajedrez
NUM_FEATURES_TOTAL = NUM_FEATURES_TABLERO + NUM_FEATURES_REGLAS  # 782

LEARNING_RATE = 0.001

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_MODEL_PATH = os.path.join(MODELS_DIR, "modelo_ajedrez_pro.h5")


def _resolver_optimizador_adam(lr=LEARNING_RATE):
    """Construye Adam(learning_rate=lr) de forma compatible con Keras 2.2.x y TF 2.x."""
    params = inspect.signature(Adam.__init__).parameters
    if "learning_rate" in params:
        return Adam(learning_rate=lr)
    return Adam(lr=lr)


def _huber_loss_keras2(y_true, y_pred, delta=1.0):
    """Implementación estándar de Huber Loss para Keras 2.2.x (entorno KNIME py3_knime_dl)."""
    error = y_true - y_pred
    abs_error = K.abs(error)
    quadratic = K.minimum(abs_error, delta)
    linear = abs_error - quadratic
    return K.mean(0.5 * K.square(quadratic) + delta * linear, axis=-1)


def _resolver_loss_huber():
    """Usa loss='huber' nativo cuando está disponible; si no, Huber compatible."""
    try:
        keras.losses.get("huber")
        return "huber"
    except Exception:
        if hasattr(keras.losses, "Huber"):
            return keras.losses.Huber()
        return _huber_loss_keras2


def construir_modelo_ajedrez_pro():
    """
    Construye y compila la red neuronal profunda para evaluación de posiciones de ajedrez.

    Entrada:
        - Capa `input_1` de forma (782,):
            * x[:, :768] -> Representación one-hot del tablero (12 x 64).
            * x[:, 768:] -> 14 features de reglas y métricas tácticas.

    Arquitectura:
        - Rama tablero (estilo NNUE):
            Dense(512, relu) -> BatchNormalization -> Dropout(0.1) ->
            Dense(256, relu) -> BatchNormalization
        - Rama reglas:
            Dense(32, relu)
        - Fusión + Bloque Residual:
            Concatenate([rama_tablero, rama_reglas]) ->
            res_in = Dense(128, relu) ->
            res_out = Dense(128, relu)(res_in) ->
            Add([res_in, res_out]) ->
            Dense(64, relu) ->
            Dense(1, tanh)
    """
    # Capa de entrada plana de 782 features (nombre fijo: input_1)
    inputs = Input(shape=(NUM_FEATURES_TOTAL,), name="input_1")

    # División interna mediante capas Lambda (con output_shape explícito para KNIME)
    entrada_tablero = Lambda(
        lambda x: x[:, :768],
        output_shape=(NUM_FEATURES_TABLERO,),
        name="split_tablero",
    )(inputs)
    entrada_reglas = Lambda(
        lambda x: x[:, 768:],
        output_shape=(NUM_FEATURES_REGLAS,),
        name="split_reglas",
    )(inputs)

    # Rama tablero (estilo NNUE)
    x_tab = Dense(512, activation="relu", name="tablero_dense_512")(entrada_tablero)
    x_tab = BatchNormalization(name="tablero_bn_1")(x_tab)
    x_tab = Dropout(0.1, name="tablero_dropout_01")(x_tab)
    x_tab = Dense(256, activation="relu", name="tablero_dense_256")(x_tab)
    x_tab = BatchNormalization(name="tablero_bn_2")(x_tab)

    # Rama reglas y métricas tácticas
    x_reg = Dense(32, activation="relu", name="reglas_dense_32")(entrada_reglas)

    # Concatenación de ambas ramas (256 + 32 = 288)
    x_concat = Concatenate(name="concat_ramas")([x_tab, x_reg])

    # Bloque residual
    # Proyección a 128 (entrada del bloque residual) -> transformación 128 -> Add
    res_entrada = Dense(128, activation="relu", name="residual_dense_128_in")(x_concat)
    res_transform = Dense(128, activation="relu", name="residual_dense_128_out")(res_entrada)
    x_res = Add(name="residual_add")([res_entrada, res_transform])

    # Cabeza de evaluación en rango [-1, 1]
    x_head = Dense(64, activation="relu", name="head_dense_64")(x_res)
    outputs = Dense(1, activation="tanh", name="output_win_prob")(x_head)

    model = Model(inputs=inputs, outputs=outputs, name="modelo_ajedrez_pro")

    # Compilación: Adam(lr=0.001), loss="huber", metrics=["mae"]
    optimizer = _resolver_optimizador_adam(LEARNING_RATE)
    loss_fn = _resolver_loss_huber()
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["mae"])

    return model


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("Construyendo modelo con backend: {}".format(KERAS_BACKEND_NAME))
    model = construir_modelo_ajedrez_pro()
    model.summary()

    # Guardar modelo base sin entrenar en formato .h5 compatible con KNIME.
    # Usamos include_optimizer=False para que cualquier versión de Keras/KNIME
    # pueda cargar el archivo .h5 sin conflictos de objetos custom de pérdida
    # (KNIME Keras Network Learner recompila con la pérdida/optimizador del flujo).
    model.save(OUTPUT_MODEL_PATH, include_optimizer=False)
    print("\n[OK] Modelo base guardado correctamente en: {}".format(OUTPUT_MODEL_PATH))


if __name__ == "__main__":
    main()
