"""
motor_ajedrez.py 

Conecta el modelo entrenado con python-chess y
elige jugadas con Minimax + poda Alfa-Beta

Convenciones (las mismas de la guia del laboratorio):
  * La red recibe 782 entradas base, en este orden:
      12 categorias de pieza x 64 casillas (P N B R Q K p n b r q k; a1..h1, a2..h8),
      turno_blancas, castle_K, castle_Q, castle_k, castle_q, ep_a..ep_h, ep_disponible
  * Si el modelo se entreno con variables adicionales del catalogo, se anaden
    dspues de las 782 en el orden del catalogo y omitiendo las no usadas
  * La evaluacion se interpreta siempre desde las blancas: mayor = mejor para blancas
    Las blancas maximizan y las negras minimizan

"""
from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import chess
import chess.polyglot

# Contrato de entrada
N_BASE = 782

CATALOGO = (
    "material_balance",
    "pieces_white",
    "pieces_black",
    "pawns_white",
    "pawns_black",
    "attacked_white",
    "attacked_black",
    "legal_moves",
    "side_in_check",
    "phase",
)

VALOR_PIEZA = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}

# Orden obligatorio: P N B R Q K (blancas) y luego p n b r q k (negras).
_TIPOS = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_OFFSET = {}
for _i, (_color, _tipo) in enumerate([(c, t) for c in (chess.WHITE, chess.BLACK) for t in _TIPOS]):
    _OFFSET[(_tipo, _color)] = _i * 64  # python-chess: a1=0, b1=1, ..., h1=7, a2=8, ..., h8=63

_IDX_TURNO = 768
_IDX_ENROQUE = 769  # K, Q, k, q
_IDX_EP = 773       # ep_a .. ep_h
_IDX_EP_DISP = 781


def ordenar_extras(extras: Iterable[str]) -> Tuple[str, ...]:
    """Valida los nombres y los devuelve en el orden del catalogo oficial."""
    pedidas = set(extras)
    desconocidas = pedidas - set(CATALOGO)
    if desconocidas:
        raise ValueError(
            f"Variables adicionales desconocidas: {sorted(desconocidas)}. "
            f"Catalogo: {list(CATALOGO)}"
        )
    return tuple(n for n in CATALOGO if n in pedidas)


def _valor_extra(board: chess.Board, nombre: str) -> float:
    W, B = chess.WHITE, chess.BLACK
    if nombre == "material_balance":
        return float(sum(
            VALOR_PIEZA[t] * (len(board.pieces(t, W)) - len(board.pieces(t, B)))
            for t in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        ))
    if nombre == "pieces_white":
        return float(len(chess.SquareSet(board.occupied_co[W])))
    if nombre == "pieces_black":
        return float(len(chess.SquareSet(board.occupied_co[B])))
    if nombre == "pawns_white":
        return float(len(board.pieces(chess.PAWN, W)))
    if nombre == "pawns_black":
        return float(len(board.pieces(chess.PAWN, B)))
    if nombre == "attacked_white":
        # casillas distintas atacadas por piezas blancas con ataques de piezas clavadas
        return float(sum(1 for sq in chess.SQUARES if board.is_attacked_by(W, sq)))
    if nombre == "attacked_black":
        return float(sum(1 for sq in chess.SQUARES if board.is_attacked_by(B, sq)))
    if nombre == "legal_moves":
        return float(board.legal_moves.count())  # del bando al que le toca jugar
    if nombre == "side_in_check":
        return 1.0 if board.is_check() else 0.0
    if nombre == "phase":
        m = sum(
            VALOR_PIEZA[t] * (len(board.pieces(t, W)) + len(board.pieces(t, B)))
            for t in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
        )
        return min(1.0, m / 62.0)
    raise ValueError(nombre)


def _codificar(board: chess.Board, extras_ord: Sequence[str], ep_modo: str) -> np.ndarray:
    v = np.zeros(N_BASE + len(extras_ord), dtype=np.float32)
    for sq, pieza in board.piece_map().items():
        v[_OFFSET[(pieza.piece_type, pieza.color)] + sq] = 1.0
    v[_IDX_TURNO] = 1.0 if board.turn == chess.WHITE else 0.0
    v[_IDX_ENROQUE + 0] = 1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0
    v[_IDX_ENROQUE + 1] = 1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0
    v[_IDX_ENROQUE + 2] = 1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0
    v[_IDX_ENROQUE + 3] = 1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0
    ep = board.ep_square



    if ep is not None and (ep_modo == "fen" or board.has_legal_en_passant()):
        v[_IDX_EP + chess.square_file(ep)] = 1.0
        v[_IDX_EP_DISP] = 1.0
    for i, nombre in enumerate(extras_ord):
        v[N_BASE + i] = _valor_extra(board, nombre)
    return v


def codificar(board: chess.Board, extras: Iterable[str] = (), ep_modo: str = "legal") -> np.ndarray:
    """Vector de entrada (float32) de una posicion: 782 + len(extras) valores."""
    return _codificar(board, ordenar_extras(extras), ep_modo)



# Evaluador red neuronal con cache y evaluacion por lotes
def _cargar_sin_lambda(keras, ruta: str):
    # reemplaza las capas Lambda (cortes de columnas) cuando su bytecode viene de otra version de python
    # no tienen pesos, asi que las predicciones quedan identicas
    class Lambda(keras.layers.Layer):  # se llama Lambda para que test_contrato_modelo la siga avisando
        def __init__(self, inicio=0, fin=None, **kw):
            super().__init__(**kw)
            self.inicio, self.fin = inicio, fin

        def call(self, x):
            return x[:, self.inicio:self.fin]

        def compute_output_shape(self, s):
            return (s[0], self.fin - self.inicio)

        def get_config(self):
            return {**super().get_config(), "inicio": self.inicio, "fin": self.fin}

        @classmethod
        def from_config(cls, config):
            n = int(config["output_shape"][0])
            nombre = config.get("name", "")
            # split_tablero = primeras n columnas, split_reglas = ultimas n columnas
            inicio, fin = (0, n) if "tablero" in nombre else (N_BASE - n, N_BASE)
            return cls(inicio, fin, name=nombre, trainable=False)

    return keras.models.load_model(ruta, compile=False, custom_objects={"Lambda": Lambda})


def cargar_modelo_keras(ruta: str):
    # keras avisa en cada llamada que recibe un tensor y no una lista, no afecta el resultado
    warnings.filterwarnings("ignore", message="The structure of .inputs. doesn't match")
    try:
        from tensorflow import keras  
    except ImportError:
        import keras  
    try:
        # el modelo trae capas Lambda, se cargan con safe_mode=False porque el .h5 es de confianza
        return keras.models.load_model(ruta, compile=False, safe_mode=False)
    except Exception:
        # tipico: EOFError en marshal.loads (Lambda guardada con otra version de python)
        return _cargar_sin_lambda(keras, ruta)


def _predictor_keras(modelo) -> Callable[[np.ndarray], np.ndarray]:
    def predecir(X: np.ndarray) -> np.ndarray:
        try:
            y = modelo(X, training=False)
            y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        except Exception:
            y = modelo.predict(X, verbose=0)
        return np.asarray(y, dtype=np.float64).reshape(len(X), -1)[:, 0]

    return predecir


class Evaluador:
    """Evalua posiciones desde la perspectiva de las blancas.

    `predecir` recibe una matriz float32 (B, N) y devuelve B valores.
    """

    def __init__(self, predecir: Callable[[np.ndarray], np.ndarray],
                 extras: Iterable[str] = (), ep_modo: str = "legal",
                 cache_max: int = 500_000):
        self.predecir = predecir
        self.extras = ordenar_extras(extras)
        self.ep_modo = ep_modo
        self.n_entradas = N_BASE + len(self.extras)
        self.cache_max = cache_max
        self.cache: dict = {}
        self.n_red = 0      # posiciones evaluadas por la red (sin contar cache)
        self.n_cache = 0    # aciertos de cache

    @classmethod
    def desde_h5(cls, ruta: str, extras: Iterable[str] = (), **kw) -> "Evaluador":
        modelo = cargar_modelo_keras(ruta)
        forma = modelo.input_shape
        if isinstance(forma, list):
            forma = forma[0]
        n_modelo = forma[-1]
        extras_ord = ordenar_extras(extras)
        esperado = N_BASE + len(extras_ord)
        if n_modelo != esperado:
            raise ValueError(
                f"El modelo espera {n_modelo} entradas, pero con extras={list(extras_ord)} "
                f"se generan {esperado}. Usa {n_modelo - N_BASE} variables adicionales "
                f"(las mismas y en el mismo orden con que se entreno)"
            )
        return cls(_predictor_keras(modelo), extras_ord, **kw)

    #  utilidades internas 
    def clave(self, board: chess.Board):
        h = chess.polyglot.zobrist_hash(board)
        return h if self.ep_modo == "legal" else (h, board.ep_square)

    def fila(self, board: chess.Board) -> np.ndarray:
        return _codificar(board, self.extras, self.ep_modo)

    def _guardar(self, clave, valor: float) -> None:
        if len(self.cache) >= self.cache_max:
            self.cache.clear()
        self.cache[clave] = valor

    def evaluar_filas(self, filas: List[np.ndarray], claves: list) -> List[float]:
        """Evalua varias filas con 1 sola llamada a la red y las guarda en cache"""
        X = np.stack(filas).astype(np.float32, copy=False)
        y = np.asarray(self.predecir(X), dtype=np.float64).reshape(-1)
        if y.shape[0] != X.shape[0]:
            raise ValueError("La red devolvio una cantidad de salidas distinta a la de posiciones")
        if not np.all(np.isfinite(y)):
            raise ValueError("La red devolvio valores no finitos (NaN o inf)")
        self.n_red += len(filas)
        for k, v in zip(claves, y):
            self._guardar(k, float(v))
        return [float(v) for v in y]

    def evaluar(self, board: chess.Board) -> float:
        k = self.clave(board)
        v = self.cache.get(k)
        if v is not None:
            self.n_cache += 1
            return v
        return self.evaluar_filas([self.fila(board)], [k])[0]


def evaluador_material(extras: Iterable[str] = ()) -> Evaluador:
    """Evaluador de prueba sirve pa probar la
    interfaz y el motor antes de tener el .h5 entrenado"""
    pesos = np.array([1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], dtype=np.float64)

    def predecir(X: np.ndarray) -> np.ndarray:
        piezas = X[:, :768].reshape(len(X), 12, 64).sum(axis=2)
        return np.tanh((piezas @ pesos) / 5.0)

    return Evaluador(predecir, extras)


# Motor minimax con poda Alfa-Beta
MATE = 1_000_000.0


class TiempoAgotado(Exception):
    pass


@dataclass
class Resultado:
    jugada: chess.Move
    puntaje: float        # desde las blancas
    profundidad: int      # profundidad completada
    nodos: int
    evals_red: int
    segundos: float


class Motor:
    def __init__(self, evaluador: Evaluador, mate: float = MATE):
        self.ev = evaluador
        self.mate = mate
        self.nodos = 0
        self._limite: Optional[float] = None

    #  terminales 
    def valor_terminal(self, board: chess.Board, ply: int = 0) -> Optional[float]:
        """Valor (desde las blancas) si la partida termino; None si continua
        Un mate mas cercano vale mas que uno lejano"""
        if board.is_checkmate():
            return -(self.mate - ply) if board.turn == chess.WHITE else (self.mate - ply)
        if (board.is_stalemate() or board.is_insufficient_material()
                or board.halfmove_clock >= 100 or board.is_repetition(3)):
            return 0.0
        return None

    #  orden de jugadas (mejora la poda) 
    @staticmethod
    def _clave_orden(board: chess.Board, m: chess.Move) -> int:
        s = 0
        if board.is_capture(m):
            victima = board.piece_type_at(m.to_square) or chess.PAWN  # captura al paso
            atacante = board.piece_type_at(m.from_square)
            s += 100 + 10 * VALOR_PIEZA[victima] - VALOR_PIEZA[atacante]
        if m.promotion:
            s += 80 + VALOR_PIEZA[m.promotion]
        if board.gives_check(m):
            s += 50
        return -s

    def _ordenar(self, board: chess.Board, primero: Optional[chess.Move] = None) -> List[chess.Move]:
        movs = sorted(board.legal_moves, key=lambda m: self._clave_orden(board, m))
        if primero is not None and primero in movs:
            movs.remove(primero)
            movs.insert(0, primero)
        return movs

    def _tick(self) -> None:
        self.nodos += 1
        if self._limite is not None and (self.nodos & 63) == 0 and time.perf_counter() > self._limite:
            raise TiempoAgotado

    #  hojas evaluadas en lote 

    def _hijos_evaluados(self, board: chess.Board, movs: Sequence[chess.Move],
                         ply: int) -> List[Tuple[chess.Move, float]]:
        """Valor (desde blancas) de la posicion resultante de cada jugada, con los
        terminales resueltos y todas las posiciones nuevas enviadas a la red
        en una sola llamada."""
        valores: List[Optional[float]] = [None] * len(movs)
        filas, claves, destino = [], [], []
        for i, m in enumerate(movs):
            board.push(m)
            t = self.valor_terminal(board, ply + 1)
            if t is not None:
                valores[i] = t
            else:
                k = self.ev.clave(board)
                c = self.ev.cache.get(k)
                if c is not None:
                    self.ev.n_cache += 1
                    valores[i] = c
                else:
                    filas.append(self.ev.fila(board))
                    claves.append(k)
                    destino.append(i)
            board.pop()
        if filas:
            for i, v in zip(destino, self.ev.evaluar_filas(filas, claves)):
                valores[i] = v
        self.nodos += len(movs)
        return list(zip(movs, valores))  # type: ignore[arg-type]

    #  busqueda 
    def _ab(self, board: chess.Board, depth: int, alpha: float, beta: float, ply: int) -> float:
        """Minimax con poda alfa-beta. La posicion NO es terminal y depth >= 1"""
        self._tick()
        maximiza = board.turn == chess.WHITE
        if depth == 1:
            hijos = self._hijos_evaluados(board, list(board.legal_moves), ply)
            vals = [v for _, v in hijos]
            return max(vals) if maximiza else min(vals)

        mejor = -float("inf") if maximiza else float("inf")
        for m in self._ordenar(board):
            board.push(m)
            t = self.valor_terminal(board, ply + 1)
            v = t if t is not None else self._ab(board, depth - 1, alpha, beta, ply + 1)
            board.pop()
            if maximiza:
                if v > mejor:
                    mejor = v
                alpha = max(alpha, mejor)
            else:
                if v < mejor:
                    mejor = v
                beta = min(beta, mejor)
            if alpha >= beta:
                break  # poda
        return mejor

    def _raiz(self, board: chess.Board, depth: int,
              previa: Optional[chess.Move]) -> Tuple[chess.Move, float]:
        maximiza = board.turn == chess.WHITE
        movs = self._ordenar(board, previa)
        if depth == 1:
            hijos = self._hijos_evaluados(board, movs, 0)
            elegir = max if maximiza else min
            m, v = elegir(hijos, key=lambda x: x[1])  # ante empate, la primera en el orden
            return m, v

        alpha, beta = -float("inf"), float("inf")
        mejor_m: Optional[chess.Move] = None
        mejor_v = -float("inf") if maximiza else float("inf")
        for m in movs:
            board.push(m)
            t = self.valor_terminal(board, 1)
            v = t if t is not None else self._ab(board, depth - 1, alpha, beta, 1)
            board.pop()
            if maximiza:
                if mejor_m is None or v > mejor_v:
                    mejor_m, mejor_v = m, v
                alpha = max(alpha, mejor_v)
            else:
                if mejor_m is None or v < mejor_v:
                    mejor_m, mejor_v = m, v
                beta = min(beta, mejor_v)
        return mejor_m, mejor_v  # type: ignore[return-value]

    def elegir_jugada(self, board: chess.Board, profundidad: int = 2,
                      tiempo: Optional[float] = None) -> Resultado:
        """Elige la mejor jugada

        profundidad: semijugadas a mirar (1 = igual que la plataforma).
        tiempo: segundos maximos; si se indica, profundiza de a una semijugada
                (la profundidad 1 siempre se completa) y devuelve el ultimo
                resultado completo
        """
        if board.is_game_over(claim_draw=False):
            raise ValueError("La partida ya termino: no hay jugadas que elegir")
        t0 = time.perf_counter()
        self.nodos = 0
        red0 = self.ev.n_red
        profundidades = range(1, profundidad + 1) if tiempo else [profundidad]
        mejor: Optional[Tuple[chess.Move, float]] = None
        alcanzada = 0
        try:
            for d in profundidades:
                self._limite = (t0 + tiempo) if (tiempo and d > 1) else None
                mejor = self._raiz(board, d, mejor[0] if mejor else None)
                alcanzada = d
        except TiempoAgotado:
            pass
        finally:
            self._limite = None
        assert mejor is not None
        return Resultado(mejor[0], mejor[1], alcanzada, self.nodos,
                         self.ev.n_red - red0, time.perf_counter() - t0)

    def jugada_plataforma(self, board: chess.Board) -> chess.Move:
        """Reproduce la seleccion de la Liga: un movimiento por adelantado, las
        blancas toman el mayor valor y las negras el menor; un mate inmediato
        prevalece sobre la red"""
        return self.elegir_jugada(board, profundidad=1).jugada


def posiciones_aleatorias(n: int, rng, min_plies: int = 4, max_plies: int = 80) -> List[chess.Board]:
    """n posiciones no terminales (con al menos 2 jugadas legales) alcanzadas
    jugando al azar, rng es un random.Random (para que sea reproducible)"""
    salida: List[chess.Board] = []
    while len(salida) < n:
        b = chess.Board()
        objetivo = rng.randint(min_plies, max_plies)
        while len(b.move_stack) < objetivo and not b.is_game_over(claim_draw=False):
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over(claim_draw=False) and b.legal_moves.count() >= 2:
            salida.append(b)
    return salida


def cargar_motor(ruta_modelo: str, extras: Iterable[str] = (), ep_modo: str = "legal") -> Motor:
    """`ruta_modelo` = ruta a un .h5, o la palabra 'material' para el evaluador de prueba"""
    if ruta_modelo == "material":
        ev = evaluador_material(extras)
        ev.ep_modo = ep_modo
    else:
        ev = Evaluador.desde_h5(ruta_modelo, extras, ep_modo=ep_modo)
    return Motor(ev)