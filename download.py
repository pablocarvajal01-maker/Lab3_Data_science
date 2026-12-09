from datasets import load_dataset
import pandas as pd

OBJETIVO = 100_000

ds = load_dataset(
    "Lichess/chess-position-evaluations",
    split="train",
    streaming=True
)

posiciones = []
fen_vistos = set()
procesados = 0

for row in ds:
    procesados += 1

    fen = row.get("fen")
    cp = row.get("cp")

    if fen is None or cp is None:
        continue

    if fen in fen_vistos:
        continue

    fen_vistos.add(fen)
    posiciones.append({"fen": fen, "cp": cp})

    if len(posiciones) >= OBJETIVO:
        break

df = pd.DataFrame(posiciones)
df.to_csv("chess_100k.csv", index=False)

print("Registros examinados:", procesados)
print("Posiciones únicas descargadas:", len(df))