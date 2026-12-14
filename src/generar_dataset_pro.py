"""
Descarga posiciones evaluadas de Lichess (Lichess/chess-position-evaluations), las
filtra y limpia, y genera:

  data/<prefijo>_fen_cp.csv     fen,cp                 -> reemplaza a chess_100k.csv (CSV Reader #1)
  data/<prefijo>_782.csv        position_id, 768 piezas, cp, turn..ep   (ya codificado, ver README_dataset.md)
  data/<prefijo>_particion.csv  position_id,particion  (train/val/test fijo, por hash del FEN)
  <prefijo>_resumen.md          conteos y estadisticas para el informe (en la raiz)

La codificacion de 782 columnas sigue el contrato del enunciado (seccion 5):
  1) piezas en orden P,N,B,R,Q,K,p,n,b,r,q,k; dentro de cada una a1,b1..h1,a2..h8  (768)
  2) turn_blancas (blancas=1)                                                       (1)
  3) castle_K, castle_Q, castle_k, castle_q                                         (4)
  4) ep_a..ep_h, ep_disponible                                                      (9)

"""
import argparse
import math
import os
import sys
import time
import zlib
from collections import Counter

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Contrato de 782 caracteristicas
# ----------------------------------------------------------------------------
PIEZAS = "PNBRQKpnbrqk"
CASILLAS = [f"{c}{r}" for r in range(1, 9) for c in "abcdefgh"]      # a1,b1,..,h1,a2,..,h8
COLUMNAS_PIEZAS = [f"{p}_{s}" for p in PIEZAS for s in CASILLAS]     # 768
COLUMNAS_EXTRA = (["turn_blancas", "castle_K", "castle_Q", "castle_k", "castle_q"]
                  + [f"ep_{c}" for c in "abcdefgh"] + ["ep_disponible"])  # 14
COLUMNAS_782 = COLUMNAS_PIEZAS + COLUMNAS_EXTRA
assert len(COLUMNAS_PIEZAS) == 768 and len(COLUMNAS_782) == 782
INDICE_PIEZA = {p: i for i, p in enumerate(PIEZAS)}

# Mismo orden de columnas que produce el workflow base despues del Joiner:
# position_id, 768 piezas, cp, turn_blancas ... ep_disponible
COLUMNAS_CSV_782 = ["position_id"] + COLUMNAS_PIEZAS + ["cp"] + COLUMNAS_EXTRA


def normalizar_fen(fen):
    """Se queda con los 4 primeros campos (tablero, turno, enroques, al paso)."""
    return " ".join(str(fen).split()[:4])


def fen_a_vector(fen):
    """FEN (>=4 campos) -> vector int8 de 782 posiciones. Lanza ValueError si es invalido."""
    campos = str(fen).split()
    if len(campos) < 4:
        raise ValueError("FEN con menos de 4 campos")
    tablero, turno, enroque, al_paso = campos[:4]
    filas = tablero.split("/")
    if len(filas) != 8:
        raise ValueError("el tablero no tiene 8 filas")
    v = np.zeros(782, dtype=np.int8)
    for i, fila in enumerate(filas):          # la primera fila del FEN es la 8
        rango = 7 - i                          # 0 = fila 1
        col = 0
        for ch in fila:
            if "1" <= ch <= "8":
                col += int(ch)
            else:
                idx = INDICE_PIEZA.get(ch)
                if idx is None or col > 7:
                    raise ValueError("pieza o fila invalida")
                v[idx * 64 + rango * 8 + col] = 1
                col += 1
        if col != 8:
            raise ValueError("fila con ancho distinto de 8")
    if turno not in ("w", "b"):
        raise ValueError("turno invalido")
    if not set(enroque) <= set("KQkq-"):
        raise ValueError("campo de enroque invalido")
    v[768] = 1 if turno == "w" else 0
    for j, d in enumerate("KQkq"):
        v[769 + j] = 1 if d in enroque else 0
    if al_paso != "-":
        if len(al_paso) != 2 or al_paso[0] not in "abcdefgh" or al_paso[1] not in "36":
            raise ValueError("casilla al paso invalida")
        v[773 + "abcdefgh".index(al_paso[0])] = 1
        v[781] = 1
    return v


def particion(fen4):
    """Asignacion fija train/val/test (80/10/10) segun el hash del FEN.
    Es estable entre ejecuciones y tamanos de dataset, y un mismo FEN siempre cae en el mismo conjunto."""
    h = zlib.crc32(fen4.encode("utf-8")) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


# ----------------------------------------------------------------------------
# Autotest (comprobaciones de la seccion 5.3 del enunciado)
# ----------------------------------------------------------------------------
def autotest():
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(("  OK   " if cond else "  FALLA ") + msg)
        ok &= bool(cond)

    ini = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    v = fen_a_vector(ini)
    check(v.shape == (782,) and np.isfinite(v).all(), "782 entradas numericas y finitas")
    check(v[:768].sum() == 32, "posicion inicial: 32 indicadores de pieza activos")
    check(list(v[768:773]) == [1, 1, 1, 1, 1], "posicion inicial: turno blancas y 4 derechos de enroque")
    check(v[773:].sum() == 0, "posicion inicial: sin captura al paso")
    check(v[PIEZAS.index("P") * 64 + CASILLAS.index("e2")] == 1, "peon blanco en e2 -> P_e2")
    check(v[PIEZAS.index("k") * 64 + CASILLAS.index("e8")] == 1, "rey negro en e8 -> k_e8")
    check(v[PIEZAS.index("R") * 64 + CASILLAS.index("a1")] == 1, "torre blanca en a1 -> R_a1")
    ep = fen_a_vector("rnbqkbnr/pppp1ppp/8/4pP2/8/8/PPPPP1PP/RNBQKBNR w KQkq e6")
    check(ep[773 + 4] == 1 and ep[781] == 1 and ep[773:781].sum() == 1, "e6 -> ep_e=1 y ep_disponible=1")
    pos = "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq -"
    v = fen_a_vector(pos)
    cuenta = sum(c.isalpha() for c in pos.split()[0])
    check(v[:768].sum() == cuenta, "suma de indicadores = numero de piezas del FEN (%d)" % cuenta)
    por_casilla = v[:768].reshape(12, 64).sum(axis=0)
    check(por_casilla.max() <= 1, "como maximo una pieza por casilla")
    check((fen_a_vector(pos) == fen_a_vector(pos)).all(), "el mismo FEN produce el mismo vector")
    check(len(set(COLUMNAS_782)) == 782, "nombres de columna unicos")
    try:
        import chess
        import random
        random.seed(0)
        b = chess.Board()
        malas = 0
        for _ in range(300):                      # partidas aleatorias -> posiciones variadas
            b = chess.Board()
            for _ in range(random.randint(0, 80)):
                mv = list(b.legal_moves)
                if not mv:
                    break
                b.push(random.choice(mv))
            f4 = normalizar_fen(b.fen(en_passant="fen"))
            v = fen_a_vector(f4)
            for sq in chess.SQUARES:
                p = b.piece_at(sq)
                for k in range(12):
                    esperado = 1 if (p and PIEZAS.index(p.symbol()) == k) else 0
                    if v[k * 64 + sq] != esperado:
                        malas += 1
            malas += int(v[768] != (1 if b.turn else 0))
        check(malas == 0, "coincide con python-chess en 300 posiciones aleatorias (piezas y turno)")
    except ImportError:
        print("  (omitido) comparacion con python-chess: instala el paquete 'chess' para activarla")
    print("RESULTADO:", "TODO OK" if ok else "HAY FALLAS")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# Fuente de datos
# ----------------------------------------------------------------------------
def filas_fuente(args):
    if args.csv_entrada:
        for bloque in pd.read_csv(args.csv_entrada, chunksize=100_000):
            for fila in bloque.to_dict("records"):
                yield fila
    else:
        from datasets import load_dataset
        ds = load_dataset("Lichess/chess-position-evaluations", split="train", streaming=True)
        if not args.sin_mezclar:
            ds = ds.shuffle(seed=args.semilla, buffer_size=args.buffer)
        for fila in ds:
            yield fila


def escribir_bloque(args, rutas, primero, filas_fen_cp, ids, bloque, cps, parts):
    pd.DataFrame(filas_fen_cp, columns=["fen", "cp"]).to_csv(
        rutas["fen_cp"], mode="a", header=primero, index=False)
    pd.DataFrame({"position_id": ids, "particion": parts}).to_csv(
        rutas["part"], mode="a", header=primero, index=False)
    if not args.sin_782:
        df = pd.DataFrame(bloque, columns=COLUMNAS_782)
        df.insert(0, "position_id", ids)
        df.insert(769, "cp", cps)
        assert list(df.columns) == COLUMNAS_CSV_782
        df.to_csv(rutas["782"], mode="a", header=primero, index=False)


def main():
    raiz_proyecto = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1_000_000, help="posiciones unicas a generar (def. 1.000.000)")
    ap.add_argument("--prefijo", default="chess_pro", help="prefijo de los archivos de salida")
    ap.add_argument("--carpeta_salida", default=os.path.join(raiz_proyecto, "data"),
                    help="carpeta de salida para los CSV (def. data/ en la raiz)")
    ap.add_argument("--carpeta_resumen", default=raiz_proyecto,
                    help="carpeta de salida para el resumen .md (def. raiz del proyecto)")
    ap.add_argument("--profundidad_minima", type=int, default=20,
                    help="descarta evaluaciones con depth menor (0 = no filtrar). Def. 20")
    ap.add_argument("--semilla", type=int, default=77)
    ap.add_argument("--buffer", type=int, default=100_000, help="buffer de mezcla del streaming")
    ap.add_argument("--sin_mezclar", action="store_true", help="no mezclar el stream")
    ap.add_argument("--sin_782", action="store_true", help="no generar el CSV de 782 columnas")
    ap.add_argument("--bloque", type=int, default=50_000, help="filas por bloque de escritura")
    ap.add_argument("--csv_entrada", default=None,
                    help="usar un CSV local (fen,cp[,depth]) en vez de descargar. Sirve para pruebas")
    ap.add_argument("--permitir_ilegales", action="store_true",
                    help="no descartar posiciones ilegales (por defecto se descartan con python-chess)")
    ap.add_argument("--sobrescribir", action="store_true", help="permitir pisar archivos existentes")
    ap.add_argument("--autotest", action="store_true", help="solo ejecutar las comprobaciones de la codificacion")
    args = ap.parse_args()

    if args.autotest:
        sys.exit(autotest())

    chess = None
    if not args.permitir_ilegales:
        try:
            import chess
        except ImportError:
            sys.exit("Falta el paquete 'chess'. Instalalo con:  pip install chess   (o usa --permitir_ilegales)")

    os.makedirs(args.carpeta_salida, exist_ok=True)
    os.makedirs(args.carpeta_resumen, exist_ok=True)
    p_csv = lambda sufijo: os.path.join(args.carpeta_salida, f"{args.prefijo}_{sufijo}")
    rutas = {
        "fen_cp": p_csv("fen_cp.csv"),
        "782": p_csv("782.csv"),
        "part": p_csv("particion.csv"),
        "resumen": os.path.join(args.carpeta_resumen, f"{args.prefijo}_resumen.md"),
    }
    usados = [r for k, r in rutas.items() if os.path.exists(r) and not (k == "782" and args.sin_782)]
    if usados and not args.sobrescribir:
        sys.exit("Ya existen archivos de salida (%s). Usa otro --prefijo o agrega --sobrescribir." % ", ".join(usados))
    for k, r in rutas.items():
        if os.path.exists(r):
            os.remove(r)

    cont = dict(leidas=0, sin_fen=0, sin_cp=0, bajo_profundidad=0, duplicadas=0, invalidas=0, ilegales=0)
    motivos_ilegal = Counter()
    vistos = set()
    cps_todos, piezas_todas, turnos_todos, parts_todas = [], [], [], []
    filas_fen_cp, ids, cps, parts = [], [], [], []
    bloque = np.zeros((args.bloque, 782), dtype=np.int8)
    m = 0           # filas en el bloque actual
    total = 0       # posiciones validas escritas o en bloque
    primero = True
    motivo = "objetivo alcanzado"
    t0 = time.time()

    try:
        for fila in filas_fuente(args):
            cont["leidas"] += 1
            fen, cp, depth = fila.get("fen"), fila.get("cp"), fila.get("depth")
            if fen is None:
                cont["sin_fen"] += 1
                continue
            if cp is None or (isinstance(cp, float) and math.isnan(cp)):
                cont["sin_cp"] += 1          # incluye posiciones con mate (cp nulo)
                continue
            if args.profundidad_minima > 0 and (depth is None or depth < args.profundidad_minima):
                cont["bajo_profundidad"] += 1
                continue
            f4 = normalizar_fen(fen)
            if f4 in vistos:
                cont["duplicadas"] += 1
                continue
            try:
                v = fen_a_vector(f4)
            except ValueError:
                cont["invalidas"] += 1
                continue
            if chess is not None:
                estado = chess.Board(f4 + " 0 1").status()
                if estado != chess.STATUS_VALID:
                    cont["ilegales"] += 1
                    for flag in chess.Status:
                        if flag != chess.STATUS_VALID and (estado & flag):
                            motivos_ilegal[flag.name] += 1
                    continue
            vistos.add(f4)
            cp = int(cp)
            bloque[m] = v
            filas_fen_cp.append((f4, cp))
            ids.append(f"Row{total}")
            cps.append(cp)
            parts.append(particion(f4))
            m += 1
            total += 1
            cps_todos.append(cp)
            piezas_todas.append(int(v[:768].sum()))
            turnos_todos.append(int(v[768]))
            parts_todas.append(parts[-1])
            if m == args.bloque or total == args.n:
                escribir_bloque(args, rutas, primero, filas_fen_cp, ids, bloque[:m], cps, parts)
                primero = False
                filas_fen_cp, ids, cps, parts, m = [], [], [], [], 0
                dt = time.time() - t0
                print(f"[{dt/60:6.1f} min] unicas: {total:>9,} | filas leidas: {cont['leidas']:>10,} | "
                      f"duplicadas: {cont['duplicadas']:,} | bajo depth: {cont['bajo_profundidad']:,}", flush=True)
            if total >= args.n:
                break
    except KeyboardInterrupt:
        motivo = "interrumpido por el usuario (Ctrl+C)"
    except Exception as e:                    # corte de red, error 429, etc.
        motivo = "error durante la lectura: %r" % (e,)
    if m:
        escribir_bloque(args, rutas, primero, filas_fen_cp, ids, bloque[:m], cps, parts)
        primero = False
    if total == 0:
        sys.exit("No se genero ninguna posicion. Motivo: %s. Contadores: %s" % (motivo, cont))
    if total < args.n and motivo == "objetivo alcanzado":
        motivo = "se agoto la fuente antes de llegar a --n"

    # ------------------------------ resumen -------------------------------
    cp_a = np.array(cps_todos, dtype=np.int64)
    pz = np.array(piezas_todas)
    tn = np.array(turnos_todos)
    pc = pd.Series(parts_todas).value_counts()
    y = np.tanh(cp_a / 500.0)
    pct = lambda x: 100.0 * float(np.mean(x))
    pcs = np.percentile(cp_a, [1, 5, 25, 50, 75, 95, 99])
    nombre_script = os.path.basename(__file__)
    pct_sin_cp = (100.0 * cont["sin_cp"] / cont["leidas"]) if cont["leidas"] > 0 else 0.0
    cb = chr(96) * 3

    resumen = f"""# Resumen del dataset generado

> **IMPORTANTE: los datasets son pesados.** `{args.prefijo}_782.csv` pesa ~1,5 GB (GitHub rechaza archivos de más de 100 MB y el `.gitignore` los excluye).
> Si no se descargan del repositorio o de Drive, se pueden **volver a generar** con un solo comando:
>
> {cb}
> python {nombre_script}
> {cb}
>
> Con la misma semilla ({args.semilla}) y la misma versión del dataset de Hugging Face debería producir el mismo resultado.
> Agregar `--sin_782` si no se necesita generar el CSV de 782 columnas ya codificadas.

## Qué entrega el script

{cb}
data/{args.prefijo}_fen_cp.csv     fen,cp                 -> reemplaza a chess_100k.csv (CSV Reader #1)
data/{args.prefijo}_782.csv        position_id, 768 piezas, cp, turn..ep   (ya codificado)
data/{args.prefijo}_particion.csv  position_id,particion  (train/val/test fijo, por hash del FEN)
{args.prefijo}_resumen.md          conteos y estadisticas para el informe (este archivo, en la raiz)
{cb}

### ¿Qué es `data/{args.prefijo}_782.csv`?
Es la matriz numérica lista para entrenar la red neuronal sin tener que procesar los textos FEN en KNIME. Contiene **784 columnas** en total (`position_id` + `cp` + las **782 características** exigidas por el contrato del enunciado):
- **`position_id`**: identificador único (`Row0`, `Row1`, ...) para cruzar con `particion.csv`.
- **768 columnas de piezas (`P_a1` .. `k_h8`)**: codificación *one-hot* de los 12 tipos de piezas (`PNBRQKpnbrqk`) sobre las 64 casillas del tablero (`1` si la pieza está en esa casilla, `0` en caso contrario).
- **`cp`**: evaluación de referencia de Stockfish en centipeones (perspectiva de blancas).
- **14 columnas de estado global**: turno (`turn_blancas`), 4 derechos de enroque (`castle_K`, `castle_Q`, `castle_k`, `castle_q`) y 9 indicadores de captura al paso (`ep_a`..`ep_h` y `ep_disponible`).

- Fuente: {'CSV local ' + args.csv_entrada if args.csv_entrada else 'Lichess/chess-position-evaluations (Hugging Face, streaming)'}
- Fin del proceso: {motivo}
- Mezcla del stream: {'no' if args.sin_mezclar or args.csv_entrada else f'si (semilla {args.semilla}, buffer {args.buffer:,})'}
- Profundidad minima exigida: {args.profundidad_minima if args.profundidad_minima > 0 else 'sin filtro'}

## Conteo de registros
| Concepto | Registros |
|---|---:|
| Filas leidas de la fuente | {cont['leidas']:,} |
| Descartadas sin FEN | {cont['sin_fen']:,} |
| Descartadas sin cp (incluye mates) | {cont['sin_cp']:,} |
| Descartadas por profundidad < {args.profundidad_minima} | {cont['bajo_profundidad']:,} |
| Descartadas por FEN repetido (4 campos) | {cont['duplicadas']:,} |
| Descartadas por FEN invalido (formato) | {cont['invalidas']:,} |
| Descartadas por posicion ilegal (python-chess) | {cont['ilegales']:,} |
| **Posiciones unicas finales** | **{total:,}** |

Motivos de posicion ilegal (una posicion puede tener varios): {dict(motivos_ilegal) if motivos_ilegal else 'ninguno / filtro desactivado'}

## Distribucion de cp (perspectiva de blancas)
- Percentiles 1/5/25/50/75/95/99: {', '.join(str(int(x)) for x in pcs)}
- Minimo / maximo: {cp_a.min()} / {cp_a.max()}
- cp exactamente 0: {pct(cp_a == 0):.2f}%
- |y_ref| < 0,05 (cercano a cero): {pct(np.abs(y) < 0.05):.2f}%
- cp < -100: {pct(cp_a < -100):.1f}% | entre -100 y 100: {pct(np.abs(cp_a) <= 100):.1f}% | cp > 100: {pct(cp_a > 100):.1f}%
- |cp| >= 2000: {pct(np.abs(cp_a) >= 2000):.2f}% | |cp| >= 10000: {pct(np.abs(cp_a) >= 10000):.2f}%
- Varianza de y_ref = tanh(cp/500): {y.var():.4f}  (MSE de predecir la media)

## Otras caracteristicas
- Turno blancas: {pct(tn == 1):.1f}%
- Piezas por posicion: media {pz.mean():.1f}, minimo {pz.min()}, maximo {pz.max()}; posiciones con 8 o menos piezas: {pct(pz <= 8):.1f}%

## Particion fija (hash del FEN)
train: {pc.get('train', 0):,} ({100*pc.get('train', 0)/total:.1f}%) | val: {pc.get('val', 0):,} ({100*pc.get('val', 0)/total:.1f}%) | test: {pc.get('test', 0):,} ({100*pc.get('test', 0)/total:.1f}%)

## Decisiones de filtrado (para el informe)
1. Se descartan filas sin `fen` o sin `cp`. Las posiciones con mate no tienen `cp`, por lo que **no forman parte del dataset** (cerca del {pct_sin_cp:.1f}% de las filas leidas).
2. Se descartan evaluaciones con `depth` menor a {args.profundidad_minima}.
3. Se deduplica por los 4 primeros campos del FEN (tablero, turno, enroques, al paso) y se conserva la primera evaluacion vista.
4. Se descartan posiciones ilegales segun `python-chess`, principalmente por derechos de enroque imposibles.
5. No se recorta `cp`. `cp` esta en perspectiva de blancas.
"""
    with open(rutas["resumen"], "w", encoding="utf-8") as f:
        f.write(resumen)
    print("\n" + resumen)
    print("Archivos generados:", ", ".join(r for k, r in rutas.items() if os.path.exists(r)))


if __name__ == "__main__":
    main()