#!/usr/bin/env python3
"""
revisar_datos.py

Estadisticas del dataset, histograma y fugas entre train / val / test
Deja una particion sin repetidos en data/chess_pro_particion_limpia.csv

  python src/revisar_datos.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(RAIZ, "data")
SALIDA = os.path.join(RAIZ, "salidas", "datos")


def clave(fen: str) -> str:
    """solo los 4 campos que ve la red"""
    return " ".join(fen.split()[:4])


def espejo(k: str) -> str:
    """misma posicion con los colores cambiados"""
    tablero, turno, enroque, ep = k.split()
    tablero = "/".join(tablero.split("/")[::-1]).swapcase()
    turno = "b" if turno == "w" else "w"
    if enroque != "-":
        enroque = "".join(sorted(enroque.swapcase(), key="KQkq".index))
    if ep != "-":
        ep = ep[0] + str(9 - int(ep[1]))
    return f"{tablero} {turno} {enroque} {ep}"


def main() -> None:
    d = pd.read_csv(os.path.join(DATA, "chess_pro_fen_cp.csv"))
    d.columns = [c.lower() for c in d.columns]
    part = pd.read_csv(os.path.join(DATA, "chess_pro_particion.csv"))
    if not {"fen", "cp"} <= set(d.columns):
        raise SystemExit(f"Se esperaban columnas fen y cp, hay {list(d.columns)}")
    if len(d) != len(part):
        raise SystemExit(f"No calzan, dataset {len(d)} filas y particion {len(part)}")
    # se asume que RowN es la fila N del dataset
    fila = part["position_id"].str.replace("Row", "").astype(int)
    d["particion"] = part.set_index(fila)["particion"].sort_index().to_numpy()

    total = len(d)
    validos = d.dropna(subset=["fen", "cp"]).copy()
    validos["cp"] = pd.to_numeric(validos["cp"], errors="coerce")
    validos = validos.dropna(subset=["cp"])
    validos["k"] = validos["fen"].map(clave)
    unicos = validos.drop_duplicates("k")
    canonicas = unicos["k"].map(lambda k: min(k, espejo(k))).nunique()

    cp = unicos["cp"]
    turno = unicos["k"].str.split().str[1]
    lineas = [
        f"registros originales: {total}",
        f"validos: {len(validos)}  |  faltantes: {total - len(validos)}",
        f"unicos: {len(unicos)}  |  repetidos: {len(validos) - len(unicos)}",
        f"unicos juntando espejos: {canonicas}",
        f"cp exactamente 0: {(cp == 0).mean():.2%}",
        f"turno blancas: {(turno == 'w').mean():.2%}  |  negras: {(turno == 'b').mean():.2%}",
        f"ventaja negras cp<-100: {(cp < -100).mean():.2%}",
        f"equilibrio: {(cp.abs() <= 100).mean():.2%}",
        f"ventaja blancas cp>100: {(cp > 100).mean():.2%}",
        f"fuera de +-1500: {(cp.abs() > 1500).mean():.2%}",
        "",
        "cp de posiciones unicas",
        cp.describe().to_string(),
        "",
    ]

    train = set(validos.loc[validos.particion == "train", "k"])
    for p in ("val", "test"):
        sub = validos.loc[validos.particion == p, "k"]
        lineas.append(f"filas de {p} que tambien estan en train: {sub.isin(train).sum()} de {len(sub)}")

    # cada posicion queda una sola vez, los repetidos se marcan como dup
    limpia = part.copy()
    buenas = fila.isin(unicos.index)
    limpia.loc[~buenas, "particion"] = "dup"
    limpia.to_csv(os.path.join(DATA, "chess_pro_particion_limpia.csv"), index=False)
    lineas += ["", "particion limpia", limpia["particion"].value_counts().to_string()]

    os.makedirs(SALIDA, exist_ok=True)
    texto = "\n".join(lineas)
    print(texto)
    with open(os.path.join(SALIDA, "resumen_datos.txt"), "w", encoding="utf-8") as f:
        f.write(texto + "\n")

    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.2))
    ejes[0].hist(cp.clip(-1500, 1500), bins=np.linspace(-1500, 1500, 101))
    ejes[0].set_xlabel("cp, recortado a 1500")
    ejes[0].set_ylabel("posiciones")
    ejes[1].hist(np.tanh(cp / 500), bins=np.linspace(-1, 1, 101))
    ejes[1].set_xlabel("tanh(cp / 500)")
    fig.tight_layout()
    fig.savefig(os.path.join(SALIDA, "distribucion_cp.png"), dpi=200)


if __name__ == "__main__":
    main()