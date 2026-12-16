import glob
import os
import re
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not os.path.exists(os.path.join(RAIZ, "src")):
    RAIZ = os.path.dirname(os.path.abspath(__file__))

CATALOGO = [
    "material_balance", "pieces_white", "pieces_black", "pawns_white",
    "pawns_black", "attacked_white", "attacked_black", "legal_moves",
    "side_in_check", "phase",
]


def detectar_4_extras():
    """Lee agregar_extras.py para sacar exactamente las 4 variables usadas."""
    ruta_extras = os.path.join(RAIZ, "src", "agregar_extras.py")
    if os.path.exists(ruta_extras):
        txt = open(ruta_extras, encoding="utf-8", errors="ignore").read()
        encontradas = [v for v in CATALOGO if re.search(rf"\b{v}\b", txt)]
        if len(encontradas) == 4:
            return ",".join(encontradas)
    # Respaldo más común del laboratorio si no se detectan automáticamente
    return "material_balance,legal_moves,side_in_check,phase"


def main():
    nuevo = os.path.join(RAIZ, "nuevoEntrenamiento", "nuevo.h5")
    if not os.path.exists(nuevo):
        sys.exit(f"No se encontró el modelo en: {nuevo}")

    corregidos = sorted(glob.glob(os.path.join(RAIZ, "Ajedrez_nuevo", "models", "corregido", "*.h5")))
    if not corregidos:
        sys.exit("No se encontraron modelos .h5 en Ajedrez_nuevo/models/corregido/")

    extras_str = detectar_4_extras()
    print(f"Variables extras detectadas para modelos corregidos: {extras_str}\n")

    # Armar lista de competidores: nuevo.h5 (sin extras) + corregidos (con @extras) + material
    competidores = [nuevo]
    for ruta in corregidos:
        competidores.append(f"{ruta}@{extras_str}")
    competidores.append("material")

    cmd = [
        sys.executable,
        os.path.join(RAIZ, "src", "torneo.py"),
        *competidores,
        "--rondas", "6",          # 12 partidas por pareja (6 con blancas, 6 con negras)
        "--profundidad", "2",     # profundidad 2 para evitar colgadas inmediatas
        "--salida", os.path.join(RAIZ, "salidas", "torneo_vs_corregidos.pgn"),
    ]

    print("Ejecutando torneo...\n")
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()