"""
Comprueba que el .h5 cumple el contrato de entrada/salida de la plataforma
 Requiere TensorFlow/Keras y el modelo

    python tests/test_contrato_modelo.py --modelo modelo.h5
    python tests/test_contrato_modelo.py --modelo modelo.h5 --extras material_balance,legal_moves

Termina con codigo 1 si falla alguna comprobacion critica
"""
import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from motor_ajedrez import (N_BASE, cargar_modelo_keras, codificar,  # noqa: E402
                           ordenar_extras, posiciones_aleatorias)

CAPAS_COMUNES = {
    "InputLayer", "Dense", "Dropout", "BatchNormalization", "Activation", "ReLU",
    "LeakyReLU", "PReLU", "ELU", "Normalization", "Rescaling", "Flatten", "Reshape",
    "Concatenate", "Add", "Multiply", "Cropping1D", "Softmax", "Lambda",
}

resultados = []


def chequeo(nombre, ok, detalle="", critico=True):
    estado = "OK   " if ok else ("FALLA" if critico else "AVISO")
    print(f"{estado} {nombre}" + (f"  ->  {detalle}" if detalle else ""))
    resultados.append((ok, critico))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--extras", default="", help="variables adicionales usadas al entrenar (coma)")
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    extras = ordenar_extras([t.strip() for t in args.extras.split(",") if t.strip()])
    n_esperado = N_BASE + len(extras)
    rng = random.Random(args.semilla)

    # 1. archivo
    existe = os.path.isfile(args.modelo)
    chequeo("el archivo existe", existe, args.modelo)
    if not existe:
        sys.exit(1)
    chequeo("extension .h5", args.modelo.lower().endswith(".h5"), critico=True)
    mb = os.path.getsize(args.modelo) / 1e6
    chequeo("tamano razonable", mb < 200, f"{mb:.2f} MB", critico=False)

    # 2. carga sin objetos personalizados
    try:
        modelo = cargar_modelo_keras(args.modelo)
        chequeo("carga con load_model sin objetos personalizados", True)
    except Exception as err:  # noqa: BLE001
        chequeo("carga con load_model sin objetos personalizados", False, f"{type(err).__name__}: {err}")
        sys.exit(1)

    # 3. entrada
    chequeo("una sola entrada", len(modelo.inputs) == 1, f"{len(modelo.inputs)} entradas")
    forma = modelo.input_shape
    forma = forma[0] if isinstance(forma, list) else forma
    chequeo("entrada con forma (B, N) y B variable",
            len(forma) == 2 and forma[0] is None, str(forma))
    chequeo(f"N = 782 + {len(extras)} extras = {n_esperado}", forma[-1] == n_esperado,
            f"el modelo espera {forma[-1]}")
    try:
        dtype = modelo.inputs[0].dtype
        dtype = getattr(dtype, "name", str(dtype))
        chequeo("entrada float32", "float32" in dtype, dtype, critico=False)
    except Exception:  # noqa: BLE001
        pass

    # 4. capas
    nombres = [type(c).__name__ for c in modelo.layers]
    raras = sorted({n for n in nombres if n not in CAPAS_COMUNES})
    chequeo("capas habituales", not raras, f"capas poco comunes: {raras}" if raras else
            f"{len(nombres)} capas: {sorted(set(nombres))}", critico=False)
    chequeo("sin capas Lambda", "Lambda" not in nombres,
            "las Lambda suelen no cargarse en otra plataforma", critico=False)

    # 5. salida y lotes
    pos = posiciones_aleatorias(300, rng)
    X = np.stack([codificar(b, extras) for b in pos]).astype(np.float32)
    ok_formas = True
    for B in (1, 2, 7, 64, 300):
        y = np.asarray(modelo.predict(X[:B], verbose=0))
        forma_ok = y.shape in ((B, 1), (B,))
        finito = bool(np.all(np.isfinite(y)))
        ok_formas &= forma_ok and finito
        if not (forma_ok and finito):
            print(f"      lote {B}: forma {y.shape}, finito={finito}")
    chequeo("salida (B,1) o (B,) y finita para B = 1, 2, 7, 64, 300", ok_formas)

    # 6. lote vs individual y determinismo
    y_lote = np.asarray(modelo.predict(X[:20], verbose=0)).reshape(-1)
    y_uno = np.array([np.asarray(modelo.predict(X[i:i + 1], verbose=0)).reshape(-1)[0] for i in range(20)])
    chequeo("evaluar en lote da lo mismo que evaluar de a una", np.allclose(y_lote, y_uno, atol=1e-4),
            f"diferencia maxima {np.max(np.abs(y_lote - y_uno)):.2e}")
    y_a = np.asarray(modelo.predict(X[:50], verbose=0))
    y_b = np.asarray(modelo.predict(X[:50], verbose=0))
    chequeo("determinista (misma entrada, misma salida)", np.array_equal(y_a, y_b))

    # 7. entradas extremas
    extremos = {
        "todo ceros": np.zeros((1, n_esperado), np.float32),
        "todo unos": np.ones((1, n_esperado), np.float32),
        "ruido 0/1": np.array([[rng.random() < 0.5 for _ in range(n_esperado)]], dtype=np.float32),
    }
    ok_ext = all(np.all(np.isfinite(modelo.predict(v, verbose=0))) for v in extremos.values())
    chequeo("salida finita con entradas extremas", ok_ext)

    # 8. el modelo no es constante
    y = np.asarray(modelo.predict(X, verbose=0)).reshape(-1)
    print(f"      salida en 300 posiciones: min {y.min():+.4f}  max {y.max():+.4f}  "
          f"media {y.mean():+.4f}  desv {y.std():.4f}")
    chequeo("la salida varia entre posiciones (modelo no constante)", float(y.std()) > 1e-6,
            critico=False)

    fallas = sum(1 for ok, critico in resultados if not ok and critico)
    avisos = sum(1 for ok, critico in resultados if not ok and not critico)
    print(f"\nResumen: {fallas} fallas criticas, {avisos} avisos.")
    sys.exit(1 if fallas else 0)


if __name__ == "__main__":
    main()