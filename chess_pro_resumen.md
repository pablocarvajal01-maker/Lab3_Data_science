# Resumen del dataset generado

> **IMPORTANTE: los datasets son pesados.** `chess_pro_782.csv` pesa ~1,5 GB (GitHub rechaza archivos de más de 100 MB y el `.gitignore` los excluye).
> Si no se descargan del repositorio o de Drive, se pueden **volver a generar** con un solo comando:
>
> ```
> python generar_dataset_pro.py
> ```
>
> Con la misma semilla (77) y la misma versión del dataset de Hugging Face debería producir el mismo resultado.
> Agregar `--sin_782` si no se necesita generar el CSV de 782 columnas ya codificadas.

## Qué entrega el script

```
data/chess_pro_fen_cp.csv     fen,cp                 -> reemplaza a chess_100k.csv (CSV Reader #1)
data/chess_pro_782.csv        position_id, 768 piezas, cp, turn..ep   (ya codificado)
data/chess_pro_particion.csv  position_id,particion  (train/val/test fijo, por hash del FEN)
chess_pro_resumen.md          conteos y estadisticas para el informe (este archivo, en la raiz)
```

### ¿Qué es `data/chess_pro_782.csv`?
Es la matriz numérica lista para entrenar la red neuronal sin tener que procesar los textos FEN en KNIME. Contiene **784 columnas** en total (`position_id` + `cp` + las **782 características** exigidas por el contrato del enunciado):
- **`position_id`**: identificador único (`Row0`, `Row1`, ...) para cruzar con `particion.csv`.
- **768 columnas de piezas (`P_a1` .. `k_h8`)**: codificación *one-hot* de los 12 tipos de piezas (`PNBRQKpnbrqk`) sobre las 64 casillas del tablero (`1` si la pieza está en esa casilla, `0` en caso contrario).
- **`cp`**: evaluación de referencia de Stockfish en centipeones (perspectiva de blancas).
- **14 columnas de estado global**: turno (`turn_blancas`), 4 derechos de enroque (`castle_K`, `castle_Q`, `castle_k`, `castle_q`) y 9 indicadores de captura al paso (`ep_a`..`ep_h` y `ep_disponible`).

- Fuente: Lichess/chess-position-evaluations (Hugging Face, streaming)
- Fin del proceso: objetivo alcanzado
- Mezcla del stream: si (semilla 77, buffer 100,000)
- Profundidad minima exigida: 20

## Conteo de registros
| Concepto | Registros |
|---|---:|
| Filas leidas de la fuente | 2,799,909 |
| Descartadas sin FEN | 0 |
| Descartadas sin cp (incluye mates) | 288,089 |
| Descartadas por profundidad < 20 | 176,852 |
| Descartadas por FEN repetido (4 campos) | 1,317,404 |
| Descartadas por FEN invalido (formato) | 45 |
| Descartadas por posicion ilegal (python-chess) | 17,519 |
| **Posiciones unicas finales** | **1,000,000** |

Motivos de posicion ilegal (una posicion puede tener varios): {'INVALID_CASTLING_RIGHTS': 17142, 'TOO_MUCH_MATERIAL': 416, 'IMPOSSIBLE_CHECK': 4}

## Distribucion de cp (perspectiva de blancas)
- Percentiles 1/5/25/50/75/95/99: -1315, -570, -62, 2, 147, 635, 3396
- Minimo / maximo: -20000 / 20000
- cp exactamente 0: 11.76%
- |y_ref| < 0,05 (cercano a cero): 26.98%
- cp < -100: 21.4% | entre -100 y 100: 49.8% | cp > 100: 28.8%
- |cp| >= 2000: 1.98% | |cp| >= 10000: 0.12%
- Varianza de y_ref = tanh(cp/500): 0.2137  (MSE de predecir la media)

## Otras caracteristicas
- Turno blancas: 50.8%
- Piezas por posicion: media 20.8, minimo 3, maximo 32; posiciones con 8 o menos piezas: 6.6%

## Particion fija (hash del FEN)
train: 799,900 (80.0%) | val: 100,047 (10.0%) | test: 100,053 (10.0%)

## Decisiones de filtrado (para el informe)
1. Se descartan filas sin `fen` o sin `cp`. Las posiciones con mate no tienen `cp`, por lo que **no forman parte del dataset** (cerca del 10.3% de las filas leidas).
2. Se descartan evaluaciones con `depth` menor a 20.
3. Se deduplica por los 4 primeros campos del FEN (tablero, turno, enroques, al paso) y se conserva la primera evaluacion vista.
4. Se descartan posiciones ilegales segun `python-chess`, principalmente por derechos de enroque imposibles.
5. No se recorta `cp`. `cp` esta en perspectiva de blancas.
