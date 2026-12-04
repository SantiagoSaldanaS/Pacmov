'''

Santiago Saldaña Subías A01708446
Diego Perea León A01708350
Felipe Pacheco Zamorano A01713238
Alejandro Flores Martínez A01708363

'''


import os
import sys

# Para mantener el código propio y el tomado externamente separados, rutamos los directorios.
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MULTIAGENT_DIR = os.path.join(ROOT_DIR, "multiagent")

# Añadimos multiagent al path.
sys.path.insert(0, MULTIAGENT_DIR)
os.chdir(MULTIAGENT_DIR)


import numpy as np
from game import Agent
import pacman
from collections import deque
import multi_agents
import graphics_utils


# Para adaptar el repositorio a nuestro uso, debemos de adaptar dos comandos.
read_command = getattr(pacman, 'read_command', getattr(pacman, 'readCommand', None))
run_games = getattr(pacman, 'run_games', getattr(pacman, 'runGames', None))


# Clase del agente de markov de Pacman.
class MarkovAgent(Agent):

    # Hereda de Agent que viene en game.py de UC Berkeley.

    # Definimos la función de inicialización (instanción).
    def __init__(self, **kwargs):

        # Pasamos los argumentos requeridos.
        super().__init__(**kwargs)

        # Matriz de transición NxN.
        self.P = None

        # Espacio de Estados S. Las casillas son coordenadas x, y.
        self.pos_to_idx = {}  # Diccionario que traduce (x, y) a núm de estado i (0, ..., N-1).
        self.idx_to_pos = {}  # Diccionario que traduce núm de estado i a (x, y).
        self.games_completed = 0
        self.wins_count = 0
        self.last_manual_action = 'Stop'

    def final(self, state):
        self.games_completed += 1
        if state.is_win():
            self.wins_count += 1
        graphics_utils.update_kiosk_stats(
            self.games_completed + 1, self.wins_count, self.games_completed
        )

    # Función auxiliar que analiza las paredes del mapa y crea los diccionarios de estados y llena P.
    def build_transition_matrix(self, gameState):

        walls = gameState.get_walls()  # Obtenemos las posiciones de las paredes.

        height = walls.height
        width = walls.width

        # Encontramos los espacios vacios.

        idx = 0  # Índice auxiliar para pasillos.

        # Por cada coordenada en x.
        for x in range(width):

            # Por cada coordenada en y.
            for y in range(height):

                # Si no hay una pared en (x, y).
                if not walls[x][y]:

                    # Almacenamos las coordenadas y el índice.
                    self.pos_to_idx[(x, y)] = idx
                    self.idx_to_pos[idx] = (x, y)
                    idx += 1

        N = len(self.pos_to_idx)  # N va a ser la longitud del diccionario de posiciones vacías.


        # Inicializamos una matriz P de ceros de tamaño N x N.

        self.P = np.zeros((N, N), dtype=float)


        # Para cada casilla, calculamos sus vecinos libres y repartimos la probabilidad de 1/k.

        directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]  # (1, 0): Este, (-1, 0): Oeste, (0, 1): Norte, (0, -1): Sur.

        # Iteramos por todas las casillas:

        for (x, y), i in self.pos_to_idx.items():

            neighbors = []  # Inicializamos vecinos en 0.

            # Iteramos por las 4 direcciones cardinales.
            for dirx, diry in directions:

                # Coordenadas de los vecinos al Norte, Sur, Este y Oeste (con soporte de túnel horizontal).
                n_x, n_y = (x + dirx) % width, y + diry

                # Si existe en el diccionario de casillas libres, es un vecino válido (no pared).

                if (n_x, n_y) in self.pos_to_idx:

                    # Lo añadimos a la lista devecinos válidos para la coordenada.
                    neighbors.append(self.pos_to_idx[(n_x, n_y)])

            # Calculamos la cantidad de vecinos de la coordenada.

            k = len(neighbors)

            # Si existe al menos un vecino:
            if k > 0:

                # La probabilidad es 1/k.
                prob = 1/k

                # Añadimos la probabilidad a todos los vecinos.

                for j in neighbors:
                    self.P[i, j] = prob
            else:

                # No hay vecinos por lo que no existe probabilidad de transición (aislada en sí misma).
                self.P[i, i] = 1


        # Todos los renglones deben de sumar 1.
        rsum = self.P.sum(axis=1)
        assert np.allclose(rsum, 1), "La matriz P no cumple con ser estocástica"
        print(f"Espacio de estados S = {N}. Matriz P creada con forma {self.P.shape}.")

        self.P2 = np.linalg.matrix_power(self.P, 2)
        self.P3 = np.linalg.matrix_power(self.P, 3)

        # Al inicio ibamos a usar la distancia Manhattan para calcular distancias de comidas y poderes, sin
        # embargo debido a lo que se explica más adelante esto no es óptimo, por lo que implementaremos BFS.
        
        self.distance_matrix = np.full((N, N), np.inf)  # Inicializamos la matriz NxN con infinitos (máx penalización).
        # La matriz [i, j] en si va a representar el número mínimo de pasos que toma llegar de i a j.

        # Iteramos tomando cada punto como salida.
        for start in range(N):  

            # Calculamos las distancias de todas las casillas  comparadas a todas las demás.
            self.distance_matrix[start, start] = 0  # La distancia de una casilla contra si misma es 0.
            queue = deque([start])  # Usamos cola FIFO para hacer el BFS que garantiza encontrar el óptimo.

            while queue:
                u = queue.popleft()

                # Buscamos a los vecinos conectados usando la matriz de markov P.
                for v in np.where(self.P[u] > 0)[0]:  # Checamos los vecinos donde hay una prob de transición desde u.

                    if self.distance_matrix[start, v] == np.inf:  
                        # Si no se había visitado la casilla v, el camino actual será el más corto. Ergo su distancia es
                        # la anterior más 1 paso.

                        self.distance_matrix[start, v] = self.distance_matrix[start, u] + 1
                        queue.append(v)


    def get_action(self, gameState):

        # Si aún no se ha generado la matriz de transiciones, la generamos.
        if self.P is None:
            self.build_transition_matrix(gameState)

        # Para decidir el movimiento del jugador (pacman), se deben de analizar los posibles movimientos de 
        # legal_actions (N, S, E, O o Stop). Descartamos Stop para evitar que el algoritmo se quede quieto.

        legal_actions = gameState.get_legal_actions(0)

        actions = [a for a in legal_actions if a != "Stop"]

        # Si no hubieran acciones posibles, dejamos que se pueda quedar quieto.
        if not actions:
            actions = legal_actions

        
        # Obtenemos las posiciones actuales de los fantasmas enemigos.
        # Si un fantasma está en (xf, yf) encontramos su estado usando i = self.pos_to_idx[(int(xf), int(yf))]-
        
        normal_ghost_index = []  # Declaramos una lista para almacenar los índices de los fantasmas.
        weak_ghost_index = []  # Declaramos una lista para almacenar los índices de los fantasmas vulnerables.

        # Por cada fantasma.
        for ghost_state in gameState.get_ghost_states():

            # Sus coordenadas (x, y).
            xf, yf = ghost_state.get_position()

            # Juntamos las coordenadas en un solo vector.
            pos = (int(xf), int(yf))

            # Si se encuentra dentro de las casillas libres.
            if pos in self.pos_to_idx:

                # El índice donde se debe de añadir.
                index = self.pos_to_idx[pos]

                # Si el fantasma es vulnerable (con mínimo tres turnos de tiempo restante):
                if ghost_state.scared_timer > 3:

                    # Lo añadimos al vector de fantasmas asustados.
                    weak_ghost_index.append(index)

                else:

                    # Lo añadimos al vector de fantasmas normales.
                    normal_ghost_index.append(index)


        
        # Utilizando la teoría de Chapman-Kolmogorov, sabemos que la probabilidad de que un fantasma pase de su casilla
        # actual i, a una libre j en m pasos es exactamente (i, j) de la m-ésima potencia de la matríz de transición.

        # Es decir: (P_ij)⌃(m) = (P⌃m)ij, donde si m = 1 es la matriz directa de P y el fantasma estará estará en el siguiente
        # turno, y si m = 2 es P⌃2 que es donde podría estar en dos turnos. Como debemos de utilizar muchas operaciones de potencia,
        # podemos calcularlas antes de la simulación del juego (es decir, cuando llenamos P). Hacemos lo mismo con m = 3.

        # Debemos asimismo establecer ciertos hiperparámetros para dirigir el comportamiento del agente correctamente.

        best_action = actions[0]  # Inicializamos la mejor acción como la primera dada.
        best_expected_val = -float("inf")  # Inicializamos el mejor valor esperado como -inf para que cualquiera mejor lo reemplace.

        # Matriz de pagos (se penaliza la muerte).

        death_penalty = -500  # Un valor lo suficientemente grande para forzar al modelo, pero que no aproxima a -inf.
        candidate_positions = []

        # Para cada acción legal a vamos a calcular su viabilidad.
        for a in actions:

            successor = gameState.generate_successor(0, a)  # Successor permite simular el movimiento de pacman.
            new_pos = successor.get_pacman_position()  # Posible nueva posición de pacman.
            new_idx = self.pos_to_idx[new_pos]  # Posible nueva posición en índice de pacman.
            candidate_positions.append((a, new_pos))

            # Calculamos la probabilidad de colisión dada por Chapman (riesgo aleatorio).
            prob_col_1 = sum(self.P[g_i, new_idx] for g_i in normal_ghost_index)
            prob_col_2 = sum(self.P2[g_i, new_idx] for g_i in normal_ghost_index)
            prob_col_3 = sum(self.P3[g_i, new_idx] for g_i in normal_ghost_index)

            # Calculamos la probabilidad de matar a un fantasma débil.
            prob_scared_1 = sum(self.P[g_i, new_idx] for g_i in weak_ghost_index)
            prob_scared_2 = sum(self.P2[g_i, new_idx] for g_i in weak_ghost_index)
            prob_scared_3 = sum(self.P3[g_i, new_idx] for g_i in weak_ghost_index)

            # Riesgo total en corto plazo.
            kill_reward = (prob_scared_1 * 200) + (0.5 * prob_scared_2 * 100) + (0.25 * prob_scared_3 * 50)
            expected_risk = (prob_col_1 * death_penalty) + (0.5 * prob_col_2 * death_penalty) + (0.25 * prob_col_3 * death_penalty) + kill_reward
            # Riesgo en 2 turnos tiene la mitad de peso, riesgo en 3 turnos un 25%. Igual para las recompensas de caza.

            # Recompensa inmediata.
            reward_score = successor.get_score() - gameState.get_score()  # Calculamos la diff entre el score anterior y el nuevo posible.

            # P̶a̶r̶a̶ ̶f̶o̶m̶e̶n̶t̶a̶r̶ ̶q̶u̶e̶ ̶e̶l̶ ̶a̶g̶e̶n̶t̶e̶ ̶v̶a̶y̶a̶ ̶h̶a̶c̶i̶a̶ ̶d̶i̶r̶e̶c̶c̶i̶o̶n̶e̶s̶ ̶d̶o̶n̶d̶e̶ ̶h̶a̶y̶ ̶c̶o̶m̶i̶d̶a̶,̶ ̶p̶o̶d̶e̶m̶o̶s̶ ̶c̶a̶l̶c̶u̶l̶a̶r̶l̶a̶ ̶d̶i̶s̶t̶a̶n̶c̶i̶a̶ ̶M̶a̶n̶h̶a̶t̶t̶a̶n̶ ̶a̶ ̶l̶a̶ ̶
            # c̶o̶m̶i̶d̶a̶ ̶m̶á̶s̶ ̶c̶e̶r̶c̶a̶n̶a̶ ̶(̶n̶o̶ ̶s̶e̶ ̶p̶u̶e̶d̶e̶ ̶u̶s̶a̶r̶ ̶e̶u̶c̶l̶i̶d̶i̶a̶n̶a̶ ̶a̶l̶ ̶s̶e̶r̶ ̶u̶n̶ ̶e̶n̶t̶o̶r̶n̶o̶ ̶c̶u̶a̶d̶r̶i̶c̶u̶l̶a̶d̶o̶)̶.̶

            # No podemos usar distancia Manhattan debido a que esta no toma en cuenta paredes (es decir, no toma en cuenta que a veces
            # para llegar al objetivo debe de incrementar la distancia hacia la meta). Por esto modificamos el código para utilizar BFS y
            # así calcular la distancia real sobre los caminos del grafo.

            food_list = successor.get_food().as_list()  # Obtenemos una lista con toda la comida.

            # U̶s̶a̶m̶o̶s̶ ̶f̶ó̶r̶m̶u̶l̶a̶ ̶M̶a̶n̶h̶a̶t̶t̶a̶n̶.̶
            # minimum_dist = min((abs(new_pos[0] - fx) + abs(new_pos[1] - fy) for fx, fy in food_list), default=0)
            
            # Distancia real sobre los caminos del laberinto usando la matriz BFS previamente calculada.
            minimum_dist = min(
                (self.distance_matrix[new_idx, self.pos_to_idx[(fx, fy)]]
                for fx, fy in food_list if (fx, fy) in self.pos_to_idx),
                default=0
            )
            # new_idx es el número de estado i donde Pacman terminaría si  tomara la acción a evaluar.
            # self.pos_to_idx[(fx, fy)] es el número de estado j donde se encuentra la comida.
            # self.dist_matrix[...] es la consulta a la memoria de complejidad O(1) para medir la distancia precomputada.
            # usamos min para minimizar esa distancia.

            # Evaluamos si hay power-ups.
            powers = successor.get_capsules()
            obtained_powers = len(gameState.get_capsules()) - len(powers)  # Determinamos si se obtuvo un power-up.

            # Si se tomó un poder se le da una recompensa.
            reward_power = obtained_powers * 150

            # Si hay fantasmas normales y hay un poder cercano, incentivamos que use el poder.
            if powers and normal_ghost_index:

                # D̶i̶s̶t̶a̶n̶c̶i̶a̶ ̶M̶a̶n̶h̶a̶t̶t̶a̶n̶ ̶m̶í̶n̶i̶m̶a̶ ̶d̶e̶ ̶l̶o̶s̶ ̶p̶o̶d̶e̶r̶e̶s̶.̶
                # minimum_power_dist = min(abs(new_pos[0] - px) + abs(new_pos[1] - py) for px, py in powers)

                # Distancia real a la cápsula más cercana (mismo proceso  que antes).
                minimum_power_dist = min(
                    (self.distance_matrix[new_idx, self.pos_to_idx[(px, py)]]
                    for px, py in powers if (px, py) in self.pos_to_idx),
                    default=0
                )

                reward_power -= 0.8*minimum_power_dist  # Se la restamos a la recompensa para que busque minimizarla.

            reward = reward_score + reward_power - (0.5 * minimum_dist if food_list else 0)  
            # Le restamos la distancia a la comida para que fomente reducirla (si no hay comida no se le resta nada).
            
       
            # Valor esperado.
            ev = reward + expected_risk

            # Si el valor esperado es el mejor hasta el momento.
            if ev > best_expected_val:

                # Lo volvemos el mejor.
                best_expected_val = ev

                # Y guardamos la acción.
                best_action = a

        # Dibujar mapa de calor de riesgo Markov (P + 0.5*P^2 + 0.25*P^3) en tiempo real
        if graphics_utils._canvas is not None:
            walls = gameState.get_walls()
            N = len(self.pos_to_idx)
            risk_vec = np.zeros(N, dtype=float)
            hunt_vec = np.zeros(N, dtype=float)
            for g_i in normal_ghost_index:
                risk_vec += self.P[g_i] + 0.5 * self.P2[g_i] + 0.25 * self.P3[g_i]
            for g_i in weak_ghost_index:
                hunt_vec += self.P[g_i] + 0.5 * self.P2[g_i] + 0.25 * self.P3[g_i]
            cells = []
            for idx in range(N):
                r = risk_vec[idx]
                h = hunt_vec[idx]
                if r > 0.03:
                    intensity = min(1.0, (r ** 0.65) * 1.15)
                    red = int(35 + intensity * 175)
                    green = int(8 + intensity * 24)
                    blue = int(6 + intensity * 14)
                    gx, gy = self.idx_to_pos[idx]
                    cells.append((gx, gy, f'#{red:02x}{green:02x}{blue:02x}'))
                elif h > 0.03:
                    intensity = min(1.0, (h ** 0.65) * 1.15)
                    red = int(6 + intensity * 18)
                    green = int(40 + intensity * 145)
                    blue = int(45 + intensity * 135)
                    gx, gy = self.idx_to_pos[idx]
                    cells.append((gx, gy, f'#{red:02x}{green:02x}{blue:02x}'))
            decision_cells = [
                (pos[0], pos[1], act == best_action) for (act, pos) in candidate_positions
            ]
            graphics_utils.draw_risk_heatmap(cells, walls.width, walls.height, decision_cells=decision_cells)

        # Modo Manual interactivo (tecla M) para que visitantes jueguen con las flechas
        if graphics_utils._manual_mode:
            keys = graphics_utils.keys_pressed()
            key_map = {
                'Up': 'North', 'w': 'North', 'W': 'North',
                'Down': 'South', 's': 'South', 'S': 'South',
                'Left': 'West', 'a': 'West', 'A': 'West',
                'Right': 'East', 'd': 'East', 'D': 'East',
            }
            for k in keys:
                if k in key_map and key_map[k] in legal_actions:
                    self.last_manual_action = key_map[k]
                    return self.last_manual_action
            if self.last_manual_action in legal_actions:
                return self.last_manual_action
            return 'Stop' if 'Stop' in legal_actions else legal_actions[0]

        # Devolvemos la mejor acción encontrada en el espacio de búsqueda.
        return best_action

            
if __name__ == '__main__':

    # Debemos de registrar el agente sin tocar multiagent.
    multi_agents.MarkovAgent = MarkovAgent

    # Inyectamos nuestro agente por defecto para que -q no asuma KeyboardAgent.
    cli_args = sys.argv[1:]
    if '-p' not in cli_args and '--pacman' not in cli_args:
        cli_args = ['-p', 'MarkovAgent'] + cli_args

    # Leemos los comandos y argumentos de la terminal.
    args = read_command(cli_args)

    # Asignamos el agente a la partida.
    args['pacman'] = MarkovAgent()

    # Simulador.
    run_games(**args)
