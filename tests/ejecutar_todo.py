"""
Ejecuta todas las pruebas del proyecto y guarda el resultado en salidas/resultado_tests.txt
Ejecutar desde la raiz del proyecto:   python tests/ejecutar_todo.py

  python tests/ejecutar_todo.py                       # todo (las partidas tardan unos minutos)
  python tests/ejecutar_todo.py --rapido              # solo pruebas, sin partidas
  python tests/ejecutar_todo.py --modelos a.h5 b.h5   # modelos a probar (por defecto los de models/)
  python tests/ejecutar_todo.py --partidas 10 --stockfish C:/ruta/stockfish.exe

Las variables extra se detectan solas por el ancho de entrada del modelo (782 + 4 usa attacked_white,
attacked_black, side_in_check y phase), con otro numero de extras indicalas con --extras

Pasos: pruebas del motor, del dataset y de las extras, contrato y comportamiento de cada modelo y,
sin --rapido, diagnostico, partidas contra aleatorio y duelo entre los modelos
Un paso con falla no detiene a los demas, al final se muestra un resumen
Termina con codigo 1 si algun paso fallo
"""
import argparse
import glob
import importlib.util
import os
import re
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUIDO = re.compile(r"oneDNN|cpu_feature_guard|absl::InitializeLog|^[IWE]0000|rebuild TensorFlow|To enable the following")


def modelos_por_defecto():
    rutas = glob.glob(os.path.join(RAIZ, "models", "*.h5")) + glob.glob(os.path.join(RAIZ, "*", "models", "*.h5"))
    return sorted(rutas)


EXTRAS_PLATAFORMA = "attacked_white,attacked_black,side_in_check,phase"


def extras_de_modelo(ruta, forzadas):
    """lista de extras a pasarle a los scripts, segun cuantas entradas tiene el modelo"""
    if forzadas is not None:
        return forzadas
    import json
    import h5py
    with h5py.File(ruta, "r") as f:
        capas = json.loads(f.attrs["model_config"])["config"]["layers"]
    forma = capas[0]["config"].get("batch_shape") or capas[0]["config"].get("batch_input_shape")
    k = int(forma[-1]) - 782
    if k == 0:
        return ""
    if k == len(EXTRAS_PLATAFORMA.split(",")):
        return EXTRAS_PLATAFORMA
    sys.exit(f"{os.path.basename(ruta)} tiene {k} variables extra, indica cuales con --extras")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", nargs="+", default=None)
    ap.add_argument("--rapido", action="store_true", help="sin partidas ni diagnostico")
    ap.add_argument("--partidas", type=int, default=20)
    ap.add_argument("--stockfish", default=None, help="ruta a Stockfish (opcional)")
    ap.add_argument("--extras", default=None, help="variables extra de todos los modelos (por defecto se detectan)")
    ap.add_argument("--salida", default=os.path.join(RAIZ, "salidas"))
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    # si se corre con otro python (por ejemplo py en vez de python) faltan las librerias
    faltan = [m for m in ("chess", "numpy", "tensorflow") if importlib.util.find_spec(m) is None]
    if faltan:
        sys.exit(f"Este Python ({sys.executable}) no tiene: {', '.join(faltan)}\n"
                 f"Instalalos con:  \"{sys.executable}\" -m pip install {' '.join(faltan)}\n"
                 "o ejecuta el script con el python donde ya las instalaste (por ejemplo python en vez de py)")
    modelos = [os.path.abspath(m) for m in (args.modelos or modelos_por_defecto())]
    if not modelos:
        sys.exit("No encontre modelos .h5. Indicalos con --modelos")
    for m in modelos:
        if not os.path.isfile(m):
            sys.exit(f"No existe el modelo: {m}")
    os.makedirs(args.salida, exist_ok=True)
    py = sys.executable
    sf = ["--stockfish", args.stockfish] if args.stockfish else []

    extras = {m: extras_de_modelo(m, args.extras) for m in modelos}
    ex = {m: (["--extras", e] if e else []) for m, e in extras.items()}

    pasos = [("pruebas del motor", [py, "tests/test_motor.py"]),
             ("pruebas del dataset", [py, "tests/test_dataset_humano.py"]),
             ("pruebas de las extras", [py, "tests/test_extras.py"])]
    for m in modelos:
        n = os.path.basename(m)
        pasos.append((f"contrato: {n}", [py, "tests/test_contrato_modelo.py", "--modelo", m] + ex[m]))
        pasos.append((f"comportamiento: {n}", [py, "tests/test_comportamiento_modelo.py", "--modelo", m] + ex[m] + sf))
    if not args.rapido:
        for m in modelos:
            n = os.path.basename(m)
            carpeta = os.path.join(args.salida, "analisis_" + os.path.splitext(n)[0])
            pasos.append((f"diagnostico: {n}", [py, "src/analizar_modelo.py", "--modelo", m,
                                                "--partidas", str(args.partidas), "--salida", carpeta] + ex[m] + sf))
            pasos.append((f"{args.partidas} partidas vs aleatorio: {n}",
                          [py, "src/jugar_consola.py", "torneo", "--modelo", m, "--rival", "aleatorio",
                           "--partidas", str(args.partidas)] + ex[m]))
        if len(modelos) >= 2:
            pgn = os.path.join(args.salida, "duelo_modelos.pgn")
            if os.path.exists(pgn):
                os.remove(pgn)  # el torneo agrega al final, asi no se mezclan corridas
            pasos.append((f"duelo: {os.path.basename(modelos[0])} vs {os.path.basename(modelos[1])}",
                          [py, "src/jugar_consola.py", "torneo", "--modelo", modelos[0], "--rival", "modelo",
                           "--modelo-rival", modelos[1], "--partidas", str(args.partidas), "--pgn", pgn]
                          + ex[modelos[0]] + (["--extras-rival", extras[modelos[1]]] if extras[modelos[1]] else [])))

    env = dict(os.environ, TF_CPP_MIN_LOG_LEVEL="3", TF_ENABLE_ONEDNN_OPTS="0", PYTHONIOENCODING="utf-8")
    log_ruta = os.path.join(args.salida, "resultado_tests.txt")
    resumen = []
    with open(log_ruta, "w", encoding="utf-8") as log:
        def decir(t=""):
            print(t)
            log.write(t + "\n")
            log.flush()

        decir(f"Python: {sys.executable}")
        for i, (nombre, cmd) in enumerate(pasos, start=1):
            decir("=" * 78)
            decir(f"[{i}/{len(pasos)}] {nombre}")
            decir("$ " + " ".join(os.path.relpath(c, RAIZ) if os.path.isabs(c) and RAIZ in c else c for c in cmd[1:]))
            decir("=" * 78)
            t0 = time.time()
            p = subprocess.Popen(cmd, cwd=RAIZ, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for linea in p.stdout:
                if not RUIDO.search(linea):
                    decir(linea.rstrip("\n"))
            p.wait()
            resumen.append((nombre, p.returncode, time.time() - t0))
            decir()

        decir("=" * 78)
        decir("RESUMEN")
        decir("=" * 78)
        for nombre, rc, seg in resumen:
            decir(f"{'OK   ' if rc == 0 else 'FALLA'}  {nombre}  ({seg:.0f} s)")
        fallas = sum(1 for _, rc, _ in resumen if rc != 0)
        decir(f"\n{len(resumen) - fallas} pasos OK, {fallas} con falla")
        decir(f"Registro completo en {log_ruta}")
    sys.exit(1 if fallas else 0)


if __name__ == "__main__":
    main()
    