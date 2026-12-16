import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

AQUI = os.path.dirname(os.path.abspath(__file__))      # carpeta nuevoEntrenamiento
RAIZ = os.path.dirname(AQUI)                              # raiz del proyecto (data/ y src/)
sys.path.insert(0, os.path.join(RAIZ, "src"))
ADMITIDAS = {"InputLayer", "Dense", "BatchNormalization", "Dropout", "Concatenate", "Add"}
TAMS = {"pequeno": (512, 256), "mediano": (1024, 512, 256), "grande": (2048, 1024, 512, 256)}

try:
    import keras
    from keras import layers
    from keras.models import Model, load_model
except ImportError:
    from tensorflow import keras
    from tensorflow.keras import layers
    from tensorflow.keras.models import Model, load_model


# ----------------------------------------------------------------- espejo de colores
def voltear(X):
    """Intercambia colores: espeja filas, piezas blancas<->negras, turno y enroques."""
    X = np.asarray(X)
    P = X[:, :768].reshape(-1, 12, 8, 8)
    P2 = np.concatenate([P[:, 6:], P[:, :6]], axis=1)[:, :, ::-1, :]
    R = X[:, 768:]
    out = np.empty_like(X)
    out[:, :768] = P2.reshape(-1, 768)
    out[:, 768] = 1 - R[:, 0]
    out[:, 769], out[:, 770], out[:, 771], out[:, 772] = R[:, 3], R[:, 4], R[:, 1], R[:, 2]
    out[:, 773:] = R[:, 5:]
    return out


# ----------------------------------------------------------------- datos
def _codificar(fens):
    from generar_dataset_pro import fen_a_vector
    return np.array([fen_a_vector(f) for f in fens], dtype=np.int8)


def cargar_datos(args):
    cache = os.path.join(args.salida_dir, "cache_datos.npz")
    if os.path.exists(cache) and not args.max_filas:
        z = np.load(cache)
        return z["X"], z["y"], z["part"]
    df = pd.read_csv(args.csv)
    part = pd.read_csv(args.particion)["particion"].values
    assert len(df) == len(part)
    if args.max_filas:
        df, part = df.iloc[:args.max_filas], part[:args.max_filas]
    print(f"Codificando {len(df):,} posiciones ...", flush=True)
    t0 = time.time()
    n = max(1, (os.cpu_count() or 2))
    trozos = np.array_split(df.fen.values, n * 8)
    if n > 1 and len(df) > 20000:
        from multiprocessing import Pool
        with Pool(n) as p:
            X = np.concatenate(p.map(_codificar, trozos))
    else:
        X = _codificar(df.fen.values)
    y = np.tanh(df.cp.values.astype(np.float64) / 500.0).astype(np.float32)
    print(f"  listo en {time.time() - t0:.0f} s", flush=True)
    if not args.max_filas:
        np.savez(cache, X=X, y=y, part=part)
    return X, y, part


class Lotes(keras.utils.Sequence):
    def __init__(self, X, y, batch, espejo, semilla):
        super().__init__()
        self.X, self.y, self.batch, self.espejo = X, y, batch, espejo
        self.rng = np.random.RandomState(semilla)
        self.orden = np.arange(len(X))
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.X) / self.batch))

    def on_epoch_end(self):
        self.rng.shuffle(self.orden)

    def __getitem__(self, i):
        idx = np.sort(self.orden[i * self.batch:(i + 1) * self.batch])
        x, y = self.X[idx], self.y[idx].copy()
        if self.espejo:
            m = self.rng.rand(len(idx)) < 0.5
            if m.any():
                x = x.copy()
                x[m] = voltear(x[m])
                y[m] = -y[m]
        return x.astype("float32"), y


# ----------------------------------------------------------------- modelo
def _lr(modelo):
    try:
        return float(modelo.optimizer.learning_rate)
    except Exception:
        return float("nan")


def _tronco(x, anchos, drop):
    for i, w in enumerate(anchos[:-1]):
        x = layers.Dense(w, activation="relu", name=f"d{i + 1}_{w}")(x)
        x = layers.BatchNormalization(name=f"bn{i + 1}")(x)
        if i < 2:
            x = layers.Dropout(drop, name=f"drop{i + 1}")(x)
    a = anchos[-1]
    h = layers.Dense(a, activation="relu", name="res_in")(x)
    o = layers.Dense(a, activation="relu", name="res_out")(h)
    x = layers.Add(name="res_add")([h, o])
    return layers.Dense(64, activation="relu", name="cabeza_64")(x)


def construir(tam="mediano", modo="aug", drop=0.1):
    anchos = TAMS[tam]
    entrada = layers.Input(shape=(782,), name="input_1")
    if modo == "aug":
        x = _tronco(entrada, anchos, drop)
        salida = layers.Dense(1, activation="tanh", name="output_win_prob")(x)
    else:  # antisim
        K = voltear(np.eye(782, dtype=np.float32))
        b = voltear(np.zeros((1, 782), np.float32))[0]
        K = K - b
        espejo = layers.Dense(782, activation="linear", trainable=False, name="espejo_fijo")
        e2 = espejo(entrada)
        espejo.set_weights([K.astype("float32"), b.astype("float32")])
        pre = layers.Dense(1, activation="linear", name="puntaje")
        # el tronco se aplica dos veces con las mismas capas (pesos compartidos)
        capas = _TroncoCompartido(anchos, drop)
        z1 = pre(capas(entrada))
        z2 = pre(capas(e2))
        c = layers.Concatenate(name="par")([z1, z2])
        resta = layers.Dense(1, activation="tanh", use_bias=False, trainable=False, name="output_win_prob")
        salida = resta(c)
        resta.set_weights([np.array([[1.0], [-1.0]], dtype="float32")])
    return Model(entrada, salida, name="ajedrez_" + modo)


class _TroncoCompartido:
    """Aplica las mismas capas a dos entradas (compartiendo pesos)."""
    def __init__(self, anchos, drop):
        self.cap = []
        for i, w in enumerate(anchos[:-1]):
            self.cap.append(layers.Dense(w, activation="relu", name=f"d{i + 1}_{w}"))
            self.cap.append(layers.BatchNormalization(name=f"bn{i + 1}"))
            if i < 2:
                self.cap.append(layers.Dropout(drop, name=f"drop{i + 1}"))
        a = anchos[-1]
        self.res_in = layers.Dense(a, activation="relu", name="res_in")
        self.res_out = layers.Dense(a, activation="relu", name="res_out")
        self.add = layers.Add(name="res_add")
        self.cab = layers.Dense(64, activation="relu", name="cabeza_64")
        self.n = 0

    def __call__(self, x):
        for c in self.cap:
            x = c(x)
        h = self.res_in(x)
        o = self.res_out(h)
        x = layers.Add(name=f"res_add_{self.n}")([h, o])
        self.n += 1
        return self.cab(x)


# ----------------------------------------------------------------- evaluacion
def mse(m, X, y, lote=8192):
    p = m.predict(X.astype("float32"), batch_size=lote, verbose=0).ravel()
    return float(np.mean((p - y) ** 2)), p


def verificar(ruta, X, y):
    import h5py
    with h5py.File(ruta, "r") as f:
        cfg = json.loads(f.attrs["model_config"].decode() if isinstance(f.attrs["model_config"], bytes) else f.attrs["model_config"])
    clases = {l["class_name"] for l in cfg["config"]["layers"]}
    assert clases <= ADMITIDAS, f"Capas no admitidas: {clases - ADMITIDAS}"
    m = load_model(ruta, compile=False)          # sin objetos custom
    assert m.input_shape[-1] == 782 and m.output_shape[-1] == 1
    p = m.predict(X[:2000].astype("float32"), verbose=0)
    assert p.shape == (2000, 1) and np.isfinite(p).all()
    print(f"[OK] {os.path.basename(ruta)}: capas {sorted(clases)} | entrada {m.input_shape} | salida finita", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(RAIZ, "data", "chess_pro_fen_cp.csv"))
    ap.add_argument("--particion", default=os.path.join(RAIZ, "data", "chess_pro_particion.csv"))
    ap.add_argument("--salida", default=os.path.join(AQUI, "DeepMirror.h5"))
    ap.add_argument("--salida_dir", default=os.path.join(AQUI, "salidas"))
    ap.add_argument("--tam", choices=list(TAMS), default="mediano")
    ap.add_argument("--modo", choices=["aug", "antisim"], default="aug")
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--paciencia", type=int, default=5)
    ap.add_argument("--semilla", type=int, default=42)
    ap.add_argument("--max_filas", type=int, default=0, help="solo para pruebas rapidas")
    ap.add_argument("--desde_pesos", default=None)
    args = ap.parse_args()
    os.makedirs(args.salida_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.salida)), exist_ok=True)
    np.random.seed(args.semilla)
    keras.utils.set_random_seed(args.semilla) if hasattr(keras.utils, "set_random_seed") else None

    X, y, part = cargar_datos(args)
    tr, va, te = (np.where(part == s)[0] for s in ("train", "val", "test"))
    print(f"train {len(tr):,} | val {len(va):,} | test {len(te):,} | MSE de predecir la media (val) = {y[va].var():.4f}", flush=True)
    Xtr, ytr, Xva, yva, Xte, yte = X[tr], y[tr], X[va], y[va], X[te], y[te]

    modelo = construir(args.tam, args.modo)
    if args.desde_pesos:
        z = np.load(args.desde_pesos, allow_pickle=True)
        modelo.set_weights([z[f"w{i}"] for i in range(len(z.files))])
    else:
        modelo.summary(print_fn=lambda s: print(s, flush=True))
        modelo.compile(optimizer=keras.optimizers.Adam(args.lr), loss="mse")
        mejor = {"mse": 9e9, "ep": 0, "w": None}
        hist = []

        class Mejor(keras.callbacks.Callback):
            def on_epoch_end(self, ep, logs=None):
                v = logs["val_loss"]
                hist.append(dict(epoca=ep + 1, mse_train=logs["loss"], mse_val=v, lr=_lr(self.model)))
                if v < mejor["mse"]:
                    mejor.update(mse=v, ep=ep + 1, w=self.model.get_weights())
                print(f"  >> epoca {ep + 1}: train {logs['loss']:.4f} | val {v:.4f} | mejor {mejor['mse']:.4f} (ep {mejor['ep']})", flush=True)

        cbs = [Mejor(),
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
               keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.paciencia, restore_best_weights=False)]
        espejo = args.modo == "aug"
        gen = Lotes(Xtr, ytr, args.batch, espejo, args.semilla)
        modelo.fit(gen, validation_data=(Xva.astype("float32"), yva), epochs=args.epocas, verbose=0, callbacks=cbs)
        modelo.set_weights(mejor["w"])
        pd.DataFrame(hist).to_csv(os.path.join(args.salida_dir, "curva_entrenamiento.csv"), index=False)
        np.savez(os.path.join(args.salida_dir, "pesos.npz"), **{f"w{i}": w for i, w in enumerate(modelo.get_weights())})
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            h = pd.DataFrame(hist)
            plt.figure(figsize=(5, 3.2)); plt.plot(h.epoca, h.mse_train, label="entrenamiento"); plt.plot(h.epoca, h.mse_val, label="validacion")
            plt.axvline(mejor["ep"], color="gray", ls=":"); plt.xlabel("epoca"); plt.ylabel("MSE (y_ref)"); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(args.salida_dir, "curva_perdida.png"), dpi=200)
        except Exception as e:
            print("sin figura:", e)

    modelo.save(args.salida, include_optimizer=False)
    m = verificar(args.salida, Xva, yva)
    mv, pv = mse(m, Xva, yva)
    mt, pt = mse(m, Xte, yte)
    sim = m.predict(voltear(Xva[:5000]).astype("float32"), verbose=0).ravel()
    corr = float(np.corrcoef(pv[:5000], sim)[0, 1])
    cp_te = np.arctanh(np.clip(yte, -0.999999, 0.999999)) * 500
    res = dict(modelo=os.path.basename(args.salida), parametros=int(m.count_params()), mse_val=mv, mse_test=mt,
               rmse_test=mt ** 0.5, mae_test=float(np.mean(np.abs(pt - yte))),
               r2_test=1 - float(np.sum((pt - yte) ** 2) / np.sum((yte - yte.mean()) ** 2)), corr_espejo_val=corr,
               mae_negras=float(np.mean(np.abs(pt - yte)[cp_te < -100])), mae_equilibrio=float(np.mean(np.abs(pt - yte)[np.abs(cp_te) <= 100])),
               mae_blancas=float(np.mean(np.abs(pt - yte)[cp_te > 100])))
    json.dump(res, open(os.path.join(args.salida_dir, "resultados.json"), "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()