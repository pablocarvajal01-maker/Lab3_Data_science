"""Crea el modelo base con la rama de variables extra, listo para entrenar en KNIME

Misma arquitectura de siempre (rama de tablero, rama de reglas, bloque residual) mas una rama
para las variables extra: normaliza (BatchNormalization) y pasa por una Dense de 16
No usa capas Lambda, corta el vector de entrada con Cropping1D
Entrada: 782 base + las extras, en el orden del catalogo de la plataforma

Con --desde copia los pesos de un modelo que ya tienes entrenado (tablero, reglas, residual y
salida) y solo la rama de extras parte de cero, asi no se pierde lo aprendido

Para KNIME corre este script con el python del entorno de KNIME, asi el .h5 queda en el formato
que ese entorno lee:
  C:\\Users\\carva\\miniconda3\\envs\\knime_keras\\python.exe src\\crear_modelo_extras.py --desde Ajedrez_nuevo\\models\\modelo_ajedrez_entrenado.h5

Para subirlo a la plataforma, ya entrenado, conviertelo con:
  python src\\quitar_lambda.py <modelo>.h5 --plataforma
"""
import argparse
import os
import sys

from quitar_lambda import N_BASE, construir, leer_pesos, nombre_peso

# el entorno de KNIME no tiene python-chess, asi que el catalogo se copia aqui
# (test_extras.py comprueba que sea igual al de motor_ajedrez.py)
CATALOGO_COPIA = ("material_balance", "pieces_white", "pieces_black", "pawns_white", "pawns_black",
                  "attacked_white", "attacked_black", "legal_moves", "side_in_check", "phase")


def ordenar_extras(extras):
    desconocidas = set(extras) - set(CATALOGO_COPIA)
    if desconocidas:
        sys.exit(f"Variables extra desconocidas: {sorted(desconocidas)}. Catalogo: {list(CATALOGO_COPIA)}")
    return tuple(n for n in CATALOGO_COPIA if n in set(extras))


EXTRAS_DEFECTO = "attacked_white,attacked_black,side_in_check,phase"
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def copiar_pesos(modelo, ruta):
    pesos = leer_pesos(ruta)
    copiadas = 0
    for capa in modelo.layers:
        if not capa.weights or capa.name not in pesos:
            continue
        previos = pesos[capa.name]
        nuevos = capa.get_weights()
        for i, w in enumerate(capa.weights):
            n = nombre_peso(w)
            if n not in previos:
                continue
            viejo = previos[n]
            if viejo.shape == nuevos[i].shape:
                nuevos[i] = viejo
            elif (capa.name == "residual_dense_128_in" and n == "kernel"
                  and viejo.shape[1] == nuevos[i].shape[1] and viejo.shape[0] < nuevos[i].shape[0]):
                k = nuevos[i] * 0.1  # las filas de las extras arrancan chicas, el modelo parte casi igual
                k[:viejo.shape[0]] = viejo
                nuevos[i] = k
            else:
                sys.exit(f"{ruta}: la capa {capa.name} no coincide ({viejo.shape} contra {nuevos[i].shape}), "
                         "usa un modelo de 782 entradas sin convertir a plataforma")
        capa.set_weights(nuevos)
        copiadas += 1
    print(f"capas copiadas de {os.path.basename(ruta)}: {copiadas}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extras", default=EXTRAS_DEFECTO)
    ap.add_argument("--desde", default=None, help="modelo de 782 entradas del que copiar los pesos")
    ap.add_argument("--salida", default=None)
    args = ap.parse_args()

    nombres = ordenar_extras([t.strip() for t in args.extras.split(",") if t.strip()])
    if not nombres:
        sys.exit("Indica al menos una variable extra")
    carpeta = os.path.join(RAIZ, "Ajedrez_nuevo", "models")
    if not os.path.isdir(carpeta):
        carpeta = os.path.join(RAIZ, "models")
    salida = args.salida or os.path.join(carpeta, "modelo_ajedrez_extras.h5")

    from tensorflow import keras
    modelo = construir(keras, plataforma=False, n_extras=len(nombres))
    if args.desde:
        copiar_pesos(modelo, args.desde)
    modelo.compile(optimizer=keras.optimizers.Adam(0.001), loss="mean_squared_error")
    modelo.save(salida)
    print(f"guardado: {salida}")
    print(f"entradas: {N_BASE} + {len(nombres)} extras = {N_BASE + len(nombres)}")
    print("orden de las extras:", ", ".join(nombres))


if __name__ == "__main__":
    main()