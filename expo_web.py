"""
Pacmov — Expo Ingeniería 60 FPS Web Kiosk
Runs the real MarkovAgent + UC Berkeley CS188 engine headless in Python
and renders at 60 FPS with smooth interpolation on an HTML5 Canvas.

Usage:
    py -3.11 expo_web.py
    py -3.11 expo_web.py --layout originalClassic --port 8765
"""

import argparse
import json
import os
import random
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
MULTIAGENT_DIR = os.path.join(ROOT_DIR, "multiagent")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if MULTIAGENT_DIR not in sys.path:
    sys.path.insert(0, MULTIAGENT_DIR)
os.chdir(MULTIAGENT_DIR)

import numpy as np
import layout as layout_mod
import pacman as pacman_mod
import ghost_agents
import text_display
from markov import MarkovAgent


class ClassicArcadeGhost(ghost_agents.GhostAgent):
    """
    Original 1980 Pac-Man ghost personalities with calibrated difficulty (Chase/Scatter):
      1: Blinky (Red)    - Direct chase on Pacman's current tile.
      2: Pinky  (Pink)   - Ambush 4 tiles ahead of Pacman's direction.
      3: Inky   (Cyan)   - Flank using Blinky's vector mirrored through 2 tiles ahead of Pacman.
      4: Clyde  (Orange) - Chases when distance > 8, retreats to SW corner when close.
    """
    DIR_VECS = {
        "North": (0, 1), "South": (0, -1), "East": (1, 0), "West": (-1, 0), "Stop": (0, 0)
    }

    def __init__(self, index, chase_prob=0.55, chase_ticks=18, cycle_ticks=24):
        super().__init__(index)
        self.chase_prob = chase_prob
        self.chase_ticks = chase_ticks
        self.cycle_ticks = cycle_ticks
        self.steps = 0

    def _target_tile(self, state, pos, width, height):
        px, py = state.get_pacman_position()
        pdir = state.get_pacman_state().get_direction()
        dx, dy = self.DIR_VECS.get(pdir, (0, 0))

        # Classic Chase / Scatter cycle calibrated by difficulty
        scatter = (self.steps % self.cycle_ticks) >= self.chase_ticks
        role = (self.index - 1) % 4
        if scatter:
            corners = [(width - 2, height - 2), (1, height - 2), (width - 2, 1), (1, 1)]
            return corners[role]

        if role == 0:  # Blinky: direct chase
            return (px, py)
        if role == 1:  # Pinky: 4 tiles ahead of Pacman
            return (px + 4 * dx, py + 4 * dy)
        if role == 2:  # Inky: flank using Blinky's position
            ax, ay = px + 2 * dx, py + 2 * dy
            ghosts = state.get_ghost_states()
            bx, by = ghosts[0].get_position() if ghosts else (px, py)
            return (2 * ax - bx, 2 * ay - by)
        # Clyde: chase if far (> 8), retreat to bottom-left corner if close
        dist = abs(pos[0] - px) + abs(pos[1] - py)
        return (px, py) if dist > 8 else (1, 1)

    def get_distribution(self, state):
        import util
        from game import Actions
        self.steps += 1
        ghost_state = state.get_ghost_state(self.index)
        legal = state.get_legal_actions(self.index)
        pos = state.get_position() if hasattr(state, 'get_position') else ghost_state.get_position()
        is_scared = ghost_state.scared_timer > 0

        # Avoid immediate 180-degree reversal unless forced (classic arcade rule)
        rev = Actions.reverse_direction(ghost_state.configuration.direction)
        non_rev = [a for a in legal if a != rev]
        candidates = non_rev if non_rev else legal

        walls = state.get_walls()
        if is_scared:
            target = state.get_pacman_position()
            choose_prob = 0.70
        else:
            target = self._target_tile(state, pos, walls.width, walls.height)
            choose_prob = self.chase_prob

        speed = 0.5 if is_scared else 1.0
        dists = []
        for a in candidates:
            vx, vy = Actions.direction_to_vector(a, speed)
            nx, ny = pos[0] + vx, pos[1] + vy
            dists.append(abs(nx - target[0]) + abs(ny - target[1]))

        best_val = max(dists) if is_scared else min(dists)
        best_actions = [a for a, d in zip(candidates, dists) if d == best_val]

        dist = util.Counter()
        for a in best_actions:
            dist[a] += choose_prob / len(best_actions)
        for a in candidates:
            dist[a] += (1.0 - choose_prob) / len(candidates)
        dist.normalize()
        return dist


def generate_procedural_layout(width=23, height=17, num_ghosts=4):
    """Generate a symmetric, braided (no dead-ends), 100% connected CS188 Pac-Man layout."""
    mid_x = width // 2
    mid_y = height // 2
    grid = [['%' for _ in range(width)] for _ in range(height)]

    # 1. Randomized DFS on odd cells in the left half (1..mid_x)
    odd_xs = list(range(1, mid_x + 1, 2))
    odd_ys = list(range(1, height - 1, 2))
    visited = set()
    start = (1, 1)
    visited.add(start)
    grid[start[1]][start[0]] = ' '
    stack = [start]

    while stack:
        cx, cy = stack[-1]
        nbrs = []
        for dx, dy in ((2, 0), (-2, 0), (0, 2), (0, -2)):
            nx, ny = cx + dx, cy + dy
            if 1 <= nx <= mid_x and 1 <= ny <= height - 2 and (nx, ny) not in visited:
                nbrs.append((nx, ny, cx + dx // 2, cy + dy // 2))
        if nbrs:
            nx, ny, wx, wy = random.choice(nbrs)
            visited.add((nx, ny))
            grid[wy][wx] = ' '
            grid[ny][nx] = ' '
            stack.append((nx, ny))
        else:
            stack.pop()

    # 2. Mirror left half to right half for classic arcade symmetry
    for y in range(1, height - 1):
        for x in range(1, mid_x + 1):
            grid[y][width - 1 - x] = grid[y][x]

    # 3. Braiding: remove dead-ends (cells with <= 1 open neighbor) on left half & mirror
    for y in range(1, height - 1):
        for x in range(1, mid_x + 1):
            if grid[y][x] != ' ':
                continue
            open_n = sum(
                1 for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if grid[y + dy][x + dx] == ' '
            )
            if open_n <= 1:
                wall_n = [
                    (x + dx, y + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                    if 1 <= x + dx <= mid_x and 1 <= y + dy <= height - 2 and grid[y + dy][x + dx] == '%'
                ]
                if wall_n:
                    wx, wy = random.choice(wall_n)
                    grid[wy][wx] = ' '
                    grid[wy][width - 1 - wx] = ' '

    # 4. Add a few extra symmetric loops for richer Pac-Man circulation
    for _ in range(6):
        rx = random.randint(2, mid_x)
        ry = random.randint(2, height - 3)
        if grid[ry][rx] == '%':
            horiz = grid[ry][rx - 1] == ' ' and grid[ry][rx + 1] == ' '
            vert = grid[ry - 1][rx] == ' ' and grid[ry + 1][rx] == ' '
            if horiz or vert:
                grid[ry][rx] = ' '
                grid[ry][width - 1 - rx] = ' '

    # 5. Ensure central ghost pocket + bottom-center Pacman corridor
    pac_pos = (mid_x, height - 2)
    grid[pac_pos[1]][pac_pos[0]] = ' '
    grid[pac_pos[1]][mid_x - 1] = ' '
    grid[pac_pos[1]][mid_x + 1] = ' '
    for gx in range(mid_x - 1, mid_x + 2):
        grid[mid_y][gx] = ' '
    grid[mid_y - 1][mid_x] = ' '

    # 6. Guarantee single connected component via BFS from Pacman
    dist = {pac_pos: 0}
    q = deque([pac_pos])
    while q:
        cx, cy = q.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if 1 <= nx < width - 1 and 1 <= ny < height - 1 and grid[ny][nx] == ' ' and (nx, ny) not in dist:
                dist[(nx, ny)] = dist[(cx, cy)] + 1
                q.append((nx, ny))

    for y in range(1, height - 1):
        for x in range(1, width - 1):
            if grid[y][x] == ' ' and (x, y) not in dist:
                grid[y][x] = '%'

    # 7. Place Pacman, Ghosts (safe BFS distance >= 6), 4 corner Capsules, and Food
    grid[pac_pos[1]][pac_pos[0]] = 'P'
    ghost_candidates = sorted(
        [p for p, d in dist.items() if d >= 6],
        key=lambda p: abs(p[0] - mid_x) + abs(p[1] - mid_y)
    )
    ghost_positions = set(ghost_candidates[:num_ghosts])
    for gx, gy in ghost_positions:
        grid[gy][gx] = 'G'

    corners = [(1, 1), (width - 2, 1), (1, height - 2), (width - 2, height - 2)]
    cap_positions = set()
    for cx, cy in corners:
        best = min(
            (p for p in dist if p != pac_pos and p not in ghost_positions and p not in cap_positions),
            key=lambda p: abs(p[0] - cx) + abs(p[1] - cy),
            default=None
        )
        if best:
            cap_positions.add(best)
            grid[best[1]][best[0]] = 'o'

    for (x, y) in dist:
        if grid[y][x] == ' ':
            grid[y][x] = '.'

    lines = [''.join(row) for row in grid]
    return layout_mod.Layout(lines)


DIFFICULTY_CFG = {
    "easy":   {"label": "Fácil",   "chase_prob": 0.35, "chase_ticks": 12, "cycle_ticks": 22},
    "normal": {"label": "Normal",  "chase_prob": 0.55, "chase_ticks": 18, "cycle_ticks": 24},
    "hard":   {"label": "Difícil", "chase_prob": 0.80, "chase_ticks": 22, "cycle_ticks": 24},
}
LEADERBOARD_PATH = os.path.join(ROOT_DIR, "leaderboard.json")


class PacmovEngine:
    def __init__(self, layout_name="originalClassic", tps=10.0):
        self.lock = threading.Lock()
        self.layout_name = layout_name
        self.tps = float(tps)
        self.solo_tps = float(tps)
        self.paused = False
        self.vs_mode = False
        self.ai_arcade_ghosts = False
        self.difficulty = "normal"
        self.desired_dir = None
        self.last_manual_dir = "Stop"
        self.show_heatmap = True

        self.games_completed = 0
        self.wins = 0
        self.losses = 0
        self.total_score = 0.0
        self.best_score = -999999
        self.vs_human_wins = 0
        self.vs_ai_wins = 0
        self.vs_ties = 0
        self.leaderboard = []
        self.last_match_record = None
        self.match_seq = 0
        self._load_leaderboard()
        self.sfx = {"start": 0, "chomp": 0, "capsule": 0, "eatghost": 0, "win": 0, "lose": 0}

        self.tick_id = 0
        self.map_id = 0
        self.last_tick_time = time.time()
        self.prev_pacman = None
        self.prev_ghosts = []
        self.prev_human_pacman = None
        self.prev_human_ghosts = []
        self.banner = None
        self.banner_until = 0.0
        self.countdown_until = 0.0

        self.agent = MarkovAgent()
        self.walls_grid = []
        self.width = 0
        self.height = 0
        self.state = None
        self.ghosts = []
        self.human_state = None
        self.human_ghosts = []
        self.rules = pacman_mod.ClassicGameRules(30)
        self.rules.quiet = True

        self._reset_game(rebuild_agent=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _load_leaderboard(self):
        try:
            if os.path.isfile(LEADERBOARD_PATH):
                with open(LEADERBOARD_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.vs_human_wins = int(data.get("vs_human_wins", 0))
                self.vs_ai_wins = int(data.get("vs_ai_wins", 0))
                self.vs_ties = int(data.get("vs_ties", 0))
                self.leaderboard = list(data.get("entries", []))[:25]
        except Exception:
            pass

    def _save_leaderboard(self):
        try:
            payload = {
                "vs_human_wins": self.vs_human_wins,
                "vs_ai_wins": self.vs_ai_wins,
                "vs_ties": self.vs_ties,
                "entries": self.leaderboard[:25],
            }
            tmp = LEADERBOARD_PATH + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, LEADERBOARD_PATH)
        except Exception:
            pass

    def submit_leaderboard(self, name):
        clean = (name or "").strip()[:16] or "Visitante"
        with self.lock:
            rec = self.last_match_record
            if not rec:
                return False
            entry = {
                "name": clean,
                "score": rec["score"],
                "ai_score": rec["ai_score"],
                "map": rec["map"],
                "difficulty": rec["difficulty"],
                "result": rec["result"],
                "ts": time.strftime("%H:%M"),
            }
            self.leaderboard.append(entry)
            self.leaderboard.sort(key=lambda e: (1 if e["result"] == "WIN" else 0, e["score"]), reverse=True)
            self.leaderboard = self.leaderboard[:25]
            self.last_match_record = None
            self._save_leaderboard()
            return True

    def _make_arcade_ghosts(self, count):
        cfg = DIFFICULTY_CFG.get(self.difficulty, DIFFICULTY_CFG["normal"])
        return [
            ClassicArcadeGhost(
                i + 1,
                chase_prob=cfg["chase_prob"],
                chase_ticks=cfg["chase_ticks"],
                cycle_ticks=cfg["cycle_ticks"],
            )
            for i in range(count)
        ]

    def set_difficulty(self, level):
        with self.lock:
            if level in DIFFICULTY_CFG and level != self.difficulty:
                self.difficulty = level
                self.banner = None
                self._reset_game(rebuild_agent=False)

    def _reset_game(self, rebuild_agent=False):
        if self.layout_name == "generative":
            lay = generate_procedural_layout(width=23, height=17, num_ghosts=4)
            rebuild_agent = True
        else:
            lay = layout_mod.get_layout(self.layout_name)
            if lay is None:
                lay = layout_mod.get_layout("originalClassic")
                self.layout_name = "originalClassic"

        if rebuild_agent:
            self.agent = MarkovAgent()

        if self.ai_arcade_ghosts:
            self.ghosts = self._make_arcade_ghosts(lay.get_num_ghosts())
        else:
            self.ghosts = [ghost_agents.RandomGhost(i + 1) for i in range(lay.get_num_ghosts())]
        game = self.rules.new_game(lay, self.agent, self.ghosts, text_display.NullGraphics(), True, False)
        self.state = game.state

        walls = self.state.get_walls()
        self.width = walls.width
        self.height = walls.height
        self.walls_grid = [[bool(walls[x][y]) for y in range(self.height)] for x in range(self.width)]

        if self.agent.P is None:
            self.agent.build_transition_matrix(self.state)

        px, py = self.state.get_pacman_position()
        self.prev_pacman = [float(px), float(py)]
        self.prev_ghosts = [[float(g.get_position()[0]), float(g.get_position()[1])] for g in self.state.get_ghost_states()]

        if self.vs_mode:
            # Human always faces classic Blinky/Pinky/Inky/Clyde calibrated by selected difficulty
            self.human_ghosts = self._make_arcade_ghosts(lay.get_num_ghosts())
            hgame = self.rules.new_game(lay, self.agent, self.human_ghosts, text_display.NullGraphics(), True, False)
            self.human_state = hgame.state
            hpx, hpy = self.human_state.get_pacman_position()
            self.prev_human_pacman = [float(hpx), float(hpy)]
            self.prev_human_ghosts = [[float(g.get_position()[0]), float(g.get_position()[1])] for g in self.human_state.get_ghost_states()]
            self.countdown_until = time.time() + 2.8
        else:
            self.human_state = None
            self.human_ghosts = []
            self.countdown_until = 0.0

        self.last_manual_dir = "Stop"
        self.desired_dir = None
        self.sfx["start"] += 1
        self.map_id += 1
        self.tick_id += 1
        self.last_tick_time = time.time()

    def toggle_vs_mode(self):
        with self.lock:
            self.vs_mode = not self.vs_mode
            self.banner = None
            if self.vs_mode:
                self.solo_tps = self.tps
                self.tps = 6.0
            else:
                self.tps = self.solo_tps
            self._reset_game(rebuild_agent=False)

    def toggle_ai_ghosts(self):
        with self.lock:
            self.ai_arcade_ghosts = not self.ai_arcade_ghosts
            self.banner = None
            self._reset_game(rebuild_agent=False)

    def set_layout(self, name):
        with self.lock:
            if name in ("originalClassic", "mediumClassic", "smallClassic", "generative"):
                if name != self.layout_name or name == "generative":
                    self.layout_name = name
                    self.banner = None
                    self._reset_game(rebuild_agent=True)

    def restart(self):
        with self.lock:
            self.banner = None
            self._reset_game(rebuild_agent=False)

    def _choose_human_action(self):
        legal = self.human_state.get_legal_actions(0)
        # Buffered arcade turn: if desired direction is legal, take it immediately
        if self.desired_dir and self.desired_dir in legal:
            self.last_manual_dir = self.desired_dir
            return self.desired_dir
        # Otherwise keep moving in the last direction until hitting a wall
        if self.last_manual_dir in legal:
            return self.last_manual_dir
        return "Stop" if "Stop" in legal else legal[0]

    def _step_vs(self):
        now = time.time()
        if now < self.countdown_until:
            return

        # 1. Step Human board if still active
        if not (self.human_state.is_win() or self.human_state.is_lose()):
            hpx, hpy = self.human_state.get_pacman_position()
            self.prev_human_pacman = [float(hpx), float(hpy)]
            self.prev_human_ghosts = [[float(g.get_position()[0]), float(g.get_position()[1])] for g in self.human_state.get_ghost_states()]
            prev_food = self.human_state.get_num_food()
            prev_cap = len(self.human_state.get_capsules())
            prev_sc = self.human_state.get_score()

            h_act = self._choose_human_action()
            self.human_state = self.human_state.generate_successor(0, h_act)
            if not (self.human_state.is_win() or self.human_state.is_lose()):
                for idx, ghost in enumerate(self.human_ghosts, start=1):
                    if self.human_state.is_win() or self.human_state.is_lose():
                        break
                    self.human_state = self.human_state.generate_successor(idx, ghost.get_action(self.human_state))

            if len(self.human_state.get_capsules()) < prev_cap:
                self.sfx["capsule"] += 1
            elif self.human_state.get_num_food() < prev_food:
                self.sfx["chomp"] += 1
            if (self.human_state.get_score() - prev_sc) >= 180 and not self.human_state.is_win():
                self.sfx["eatghost"] += 1
            if self.human_state.is_lose():
                self.sfx["lose"] += 1

        # 2. Step Pacmov AI board if still active
        if not (self.state.is_win() or self.state.is_lose()):
            px, py = self.state.get_pacman_position()
            self.prev_pacman = [float(px), float(py)]
            self.prev_ghosts = [[float(g.get_position()[0]), float(g.get_position()[1])] for g in self.state.get_ghost_states()]
            a_act = self.agent.get_action(self.state)
            self.state = self.state.generate_successor(0, a_act)
            if not (self.state.is_win() or self.state.is_lose()):
                for idx, ghost in enumerate(self.ghosts, start=1):
                    if self.state.is_win() or self.state.is_lose():
                        break
                    self.state = self.state.generate_successor(idx, ghost.get_action(self.state))

        self.tick_id += 1
        self.last_tick_time = time.time()

        # 3. Check 1v1 Match Winner
        # Rules:
        # - Human dies while AI is still alive -> immediate AI win.
        # - AI dies -> Human keeps playing (wins if clears map; if Human also dies later, higher score wins).
        # - Either clears the map -> immediate win for that side.
        h_win, h_lose = self.human_state.is_win(), self.human_state.is_lose()
        a_win, a_lose = self.state.is_win(), self.state.is_lose()
        h_score = int(self.human_state.get_score())
        a_score = int(self.state.get_score())

        if h_win and not a_win:
            self.vs_human_wins += 1
            self.sfx["win"] += 1
            self.match_seq += 1
            self.last_match_record = {"id": self.match_seq, "score": h_score, "ai_score": a_score, "map": self.layout_name, "difficulty": self.difficulty, "result": "WIN"}
            self._save_leaderboard()
            self.banner = {"type": "win", "text": f"¡GANÓ EL HUMANO! ({h_score} vs {a_score})"}
            self.banner_until = time.time() + 3.2
        elif a_win and not h_win:
            self.vs_ai_wins += 1
            self.sfx["lose"] += 1
            self.match_seq += 1
            self.last_match_record = {"id": self.match_seq, "score": h_score, "ai_score": a_score, "map": self.layout_name, "difficulty": self.difficulty, "result": "LOSS"}
            self._save_leaderboard()
            self.banner = {"type": "lose", "text": f"¡GANÓ PACMOV! ({a_score} vs {h_score})"}
            self.banner_until = time.time() + 3.2
        elif h_lose and not a_lose:
            self.vs_ai_wins += 1
            self.match_seq += 1
            self.last_match_record = {"id": self.match_seq, "score": h_score, "ai_score": a_score, "map": self.layout_name, "difficulty": self.difficulty, "result": "LOSS"}
            self._save_leaderboard()
            self.banner = {"type": "lose", "text": f"¡GANÓ PACMOV! (Humano eliminado · {a_score} vs {h_score})"}
            self.banner_until = time.time() + 3.2
        elif h_lose and a_lose:
            self.match_seq += 1
            if h_score > a_score:
                self.vs_human_wins += 1
                self.sfx["win"] += 1
                res = "WIN"
                self.banner = {"type": "win", "text": f"¡GANÓ EL HUMANO POR PUNTOS! ({h_score} vs {a_score})"}
            elif a_score > h_score:
                self.vs_ai_wins += 1
                res = "LOSS"
                self.banner = {"type": "lose", "text": f"¡GANÓ PACMOV POR PUNTOS! ({a_score} vs {h_score})"}
            else:
                self.vs_ties += 1
                res = "TIE"
                self.banner = {"type": "win", "text": f"EMPATE ({h_score} pts)"}
            self.last_match_record = {"id": self.match_seq, "score": h_score, "ai_score": a_score, "map": self.layout_name, "difficulty": self.difficulty, "result": res}
            self._save_leaderboard()
            self.banner_until = time.time() + 3.2

    def _step_once(self):
        now = time.time()
        if self.banner is not None:
            if now >= self.banner_until:
                self.banner = None
                self._reset_game(rebuild_agent=False)
            return

        if self.vs_mode and self.human_state is not None:
            self._step_vs()
            return

        px, py = self.state.get_pacman_position()
        self.prev_pacman = [float(px), float(py)]
        self.prev_ghosts = [[float(g.get_position()[0]), float(g.get_position()[1])] for g in self.state.get_ghost_states()]
        prev_food_cnt = self.state.get_num_food()
        prev_cap_cnt = len(self.state.get_capsules())
        prev_score = self.state.get_score()

        # 1. Pacman move (Solo IA Markov)
        action = self.agent.get_action(self.state)
        self.state = self.state.generate_successor(0, action)

        # 2. Ghost moves if game not ended
        if not (self.state.is_win() or self.state.is_lose()):
            for idx, ghost in enumerate(self.ghosts, start=1):
                if self.state.is_win() or self.state.is_lose():
                    break
                g_action = ghost.get_action(self.state)
                self.state = self.state.generate_successor(idx, g_action)

        # Detect sound events
        if len(self.state.get_capsules()) < prev_cap_cnt:
            self.sfx["capsule"] += 1
        elif self.state.get_num_food() < prev_food_cnt:
            self.sfx["chomp"] += 1
        if (self.state.get_score() - prev_score) >= 180 and not self.state.is_win():
            self.sfx["eatghost"] += 1

        self.tick_id += 1
        self.last_tick_time = time.time()

        # 3. Check end of game
        if self.state.is_win() or self.state.is_lose():
            score = self.state.get_score()
            self.games_completed += 1
            self.total_score += score
            if score > self.best_score:
                self.best_score = score
            if self.state.is_win():
                self.wins += 1
                self.sfx["win"] += 1
                self.banner = {"type": "win", "text": f"¡VICTORIA! +{int(score)} pts"}
            else:
                self.losses += 1
                self.sfx["lose"] += 1
                self.banner = {"type": "lose", "text": f"FIN DE PARTIDA · {int(score)} pts"}
            self.banner_until = time.time() + 1.4

    def _loop(self):
        while True:
            with self.lock:
                tps = max(1.0, min(30.0, self.tps))
                paused = self.paused
                if not paused:
                    try:
                        self._step_once()
                    except Exception as exc:
                        print("Step error:", exc)
                        self._reset_game(rebuild_agent=False)
            time.sleep(1.0 / tps)

    def _compute_heatmap(self):
        if not self.show_heatmap or self.agent.P is None:
            return [], []
        N = len(self.agent.pos_to_idx)
        risk_vec = np.zeros(N, dtype=float)
        hunt_vec = np.zeros(N, dtype=float)
        for gs in self.state.get_ghost_states():
            gx, gy = gs.get_position()
            pos = (int(round(gx)), int(round(gy)))
            if pos in self.agent.pos_to_idx:
                gi = self.agent.pos_to_idx[pos]
                vec = self.agent.P[gi] + 0.5 * self.agent.P2[gi] + 0.25 * self.agent.P3[gi]
                if gs.scared_timer > 3:
                    hunt_vec += vec
                else:
                    risk_vec += vec
        risk_cells = []
        hunt_cells = []
        for idx in range(N):
            r = float(risk_vec[idx])
            h = float(hunt_vec[idx])
            if r > 0.025:
                gx, gy = self.agent.idx_to_pos[idx]
                risk_cells.append([gx, gy, round(min(1.0, (r ** 0.65) * 1.15), 3)])
            elif h > 0.025:
                gx, gy = self.agent.idx_to_pos[idx]
                hunt_cells.append([gx, gy, round(min(1.0, (h ** 0.65) * 1.15), 3)])
        return risk_cells, hunt_cells

    def get_snapshot(self):
        with self.lock:
            pac_state = self.state.get_pacman_state()
            px, py = pac_state.get_position()
            p_dir = pac_state.get_direction()

            ghosts_data = []
            for i, gs in enumerate(self.state.get_ghost_states()):
                gx, gy = gs.get_position()
                pg = self.prev_ghosts[i] if i < len(self.prev_ghosts) else [float(gx), float(gy)]
                ghosts_data.append({
                    "x": float(gx),
                    "y": float(gy),
                    "px": pg[0],
                    "py": pg[1],
                    "dir": gs.get_direction(),
                    "scared": int(gs.scared_timer),
                })

            food = self.state.get_food().as_list()
            capsules = list(self.state.get_capsules())
            risk_cells, hunt_cells = self._compute_heatmap()
            avg_score = (self.total_score / self.games_completed) if self.games_completed > 0 else 0.0
            win_rate = (self.wins / self.games_completed * 100.0) if self.games_completed > 0 else 0.0
            ai_status = "win" if self.state.is_win() else ("lose" if self.state.is_lose() else "playing")

            human_payload = None
            countdown = 0
            if self.vs_mode and self.human_state is not None:
                rem = self.countdown_until - time.time()
                countdown = int(rem) + 1 if rem > 0 else 0
                hp_state = self.human_state.get_pacman_state()
                hpx, hpy = hp_state.get_position()
                h_ghosts = []
                for i, gs in enumerate(self.human_state.get_ghost_states()):
                    gx, gy = gs.get_position()
                    pg = self.prev_human_ghosts[i] if i < len(self.prev_human_ghosts) else [float(gx), float(gy)]
                    h_ghosts.append({
                        "x": float(gx), "y": float(gy), "px": pg[0], "py": pg[1],
                        "dir": gs.get_direction(), "scared": int(gs.scared_timer),
                    })
                h_food = self.human_state.get_food().as_list()
                h_status = "win" if self.human_state.is_win() else ("lose" if self.human_state.is_lose() else "playing")
                human_payload = {
                    "pacman": {
                        "x": float(hpx), "y": float(hpy),
                        "px": self.prev_human_pacman[0], "py": self.prev_human_pacman[1],
                        "dir": hp_state.get_direction(),
                    },
                    "ghosts": h_ghosts,
                    "food": h_food,
                    "food_left": len(h_food),
                    "capsules": list(self.human_state.get_capsules()),
                    "score": int(self.human_state.get_score()),
                    "status": h_status,
                }

            return {
                "tick": self.tick_id,
                "map_id": self.map_id,
                "tps": self.tps,
                "layout": self.layout_name,
                "width": self.width,
                "height": self.height,
                "walls": self.walls_grid,
                "pacman": {
                    "x": float(px),
                    "y": float(py),
                    "px": self.prev_pacman[0],
                    "py": self.prev_pacman[1],
                    "dir": p_dir,
                },
                "ghosts": ghosts_data,
                "food": food,
                "food_left": len(food),
                "capsules": capsules,
                "risk": risk_cells,
                "hunt": hunt_cells,
                "score": int(self.state.get_score()),
                "ai_status": ai_status,
                "paused": self.paused,
                "vs_mode": self.vs_mode,
                "ai_arcade_ghosts": self.ai_arcade_ghosts,
                "difficulty": self.difficulty,
                "countdown": countdown,
                "human": human_payload,
                "vs_stats": {
                    "human_wins": self.vs_human_wins,
                    "ai_wins": self.vs_ai_wins,
                    "ties": self.vs_ties,
                },
                "leaderboard": self.leaderboard[:10],
                "pending_save": self.last_match_record,
                "heatmap": self.show_heatmap,
                "banner": self.banner,
                "sfx": dict(self.sfx),
                "stats": {
                    "game": self.games_completed + 1,
                    "completed": self.games_completed,
                    "wins": self.wins,
                    "losses": self.losses,
                    "win_rate": round(win_rate, 1),
                    "avg_score": int(round(avg_score)),
                    "best_score": int(self.best_score) if self.games_completed > 0 else 0,
                },
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Pacmov · Agente Autónomo (Cadenas de Markov)</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  /* Carbon-style dark theme (Gray-100): hairline borders, zero neon, blue-60 accent */
  :root {
    --bg: #0b0b0b;
    --layer: #161616;
    --layer-2: #262626;
    --line: #393939;
    --ink: #f4f4f4;
    --muted: #a8a8a8;
    --acc: #0f62fe;
    --acc-hi: #4589ff;
    --yellow: #f1c21b;
    --err: #fa4d56;
    --ok: #42be65;
  }
  * { box-sizing: border-box; user-select: none; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: var(--bg); color: var(--ink);
    font: 14px/1.4 "IBM Plex Sans", system-ui, -apple-system, sans-serif;
    overflow: hidden;
  }

  /* Top Shell Header (48px) */
  #top {
    position: fixed; top: 0; left: 0; right: 0; height: 48px;
    background: var(--layer); border-bottom: 1px solid var(--line);
    display: flex; align-items: stretch; z-index: 6; color: var(--ink);
  }
  #brand {
    display: flex; align-items: center; gap: 10px;
    padding: 0 16px; border-right: 1px solid var(--line); white-space: nowrap;
  }
  #brand h1 { margin: 0; font-size: 14px; font-weight: 600; letter-spacing: .1px; }
  #brand span { font-size: 13px; color: var(--muted); font-weight: 400; }

  #nav-maps { display: flex; flex: 1; overflow-x: auto; }
  #nav-maps button {
    background: transparent; border: 0; border-bottom: 2px solid transparent;
    color: var(--muted); padding: 0 16px; height: 48px;
    font: 400 13px "IBM Plex Sans", sans-serif; cursor: pointer; white-space: nowrap;
  }
  #nav-maps button:hover { background: var(--layer-2); color: var(--ink); }
  #nav-maps button.on { color: #fff; border-bottom-color: var(--acc); background: var(--layer-2); font-weight: 500; }

  #live {
    display: flex; align-items: center; gap: 12px;
    padding: 0 16px; border-left: 1px solid var(--line);
    font-size: 13px; color: var(--muted); white-space: nowrap;
  }
  #live .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--err); animation: bl 1.6s infinite; }
  @keyframes bl { 50% { opacity: .25; } }
  #live button {
    background: transparent; border: 1px solid var(--line); border-radius: 0;
    color: var(--ink); padding: 0 12px; height: 30px;
    font: 400 12px "IBM Plex Sans", sans-serif; cursor: pointer;
  }
  #live button:hover { background: var(--layer-2); border-color: var(--acc-hi); }

  /* Main Stage */
  #stage {
    position: fixed; top: 48px; left: 0; right: 330px; bottom: 56px;
    display: flex; align-items: center; justify-content: center;
    background: #000000; padding: 12px; overflow: hidden;
  }
  body.vs #side { display: none; }
  body.vs #stage, body.vs #ctrl { right: 0; }
  body.vs #stage { padding: 0; }

  #solo-wrap { width: 100%; height: 100%; display: flex; align-items: center; justify-content: center; }
  body.vs #solo-wrap { display: none; }

  #vs-wrap {
    display: none; width: 100%; height: 100%;
    grid-template-columns: 1fr 1fr; gap: 1px; background: var(--line);
  }
  body.vs #vs-wrap { display: grid; }
  .vs-pane {
    display: flex; flex-direction: column; background: #000000;
    min-width: 0; min-height: 0; overflow: hidden; position: relative;
  }
  .vs-pane.human .vs-hdr { border-top: 3px solid var(--yellow); }
  .vs-pane.ai .vs-hdr { border-top: 3px solid var(--acc); }
  .vs-hdr {
    height: 44px; flex: none; background: var(--layer); border-bottom: 1px solid var(--line);
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 16px; font-size: 13px;
  }
  .vs-hdr .who { font-weight: 600; display: flex; align-items: center; gap: 8px; font-size: 14px; }
  .vs-pane.human .who > span:first-child { color: var(--yellow); }
  .vs-pane.ai .who > span:first-child { color: var(--acc-hi); }
  .vs-hdr .tag { font-size: 11px; font-weight: 400; color: var(--muted); padding: 2px 6px; border: 1px solid var(--line); }
  .vs-hdr .meta { display: flex; align-items: center; gap: 16px; font-variant-numeric: tabular-nums; }
  .vs-hdr .sc { color: var(--yellow); font-weight: 600; font-size: 15px; }
  .vs-hdr .fl { color: var(--muted); font-size: 12px; }
  .vs-hdr .st-dead { color: var(--err); font-weight: 600; font-size: 12px; }
  .vs-hdr .st-win { color: var(--ok); font-weight: 600; font-size: 12px; }
  .vs-body {
    flex: 1; display: flex; align-items: center; justify-content: center;
    padding: 10px; min-height: 0; overflow: hidden; position: relative;
  }
  .vs-intro {
    position: absolute; inset: 0; display: none; flex-direction: column;
    align-items: center; justify-content: center; text-align: center;
    background: rgba(11, 11, 11, 0.82); z-index: 8; pointer-events: none; padding: 24px;
  }
  .vs-intro.show { display: flex; }
  .vs-intro .role { font-size: 32px; font-weight: 600; letter-spacing: .5px; margin-bottom: 6px; }
  .vs-pane.human .vs-intro .role { color: var(--yellow); }
  .vs-pane.ai .vs-intro .role { color: var(--acc-hi); }
  .vs-intro .sub { font-size: 14px; color: var(--ink); margin-bottom: 16px; }
  .vs-intro .num {
    font-size: 56px; font-weight: 600; font-variant-numeric: tabular-nums;
    color: #fff; padding: 6px 24px; border: 1px solid var(--line); background: var(--layer);
  }
  canvas.board-cv { display: block; background: #000000; }

  #vs-scoreboard {
    display: none; align-items: center; gap: 8px;
    padding: 0 14px; border-left: 1px solid var(--line);
    font-size: 13px; font-variant-numeric: tabular-nums; white-space: nowrap;
  }
  body.vs #vs-scoreboard { display: flex; }
  #vs-scoreboard b { color: var(--ink); font-weight: 600; }
  #vs-scoreboard .hu { color: var(--yellow); }
  #vs-scoreboard .ai { color: var(--acc-hi); }

  #countdown {
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    padding: 18px 36px; font-size: 48px; font-weight: 600; font-variant-numeric: tabular-nums;
    background: var(--layer); color: var(--yellow); border: 1px solid var(--line);
    border-left: 4px solid var(--acc); pointer-events: none; display: none; z-index: 10;
  }
  #countdown.show { display: block; }

  .banner {
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    padding: 14px 28px; font-size: 22px; font-weight: 600; letter-spacing: .3px;
    pointer-events: none; opacity: 0; transition: opacity 0.15s;
    background: var(--layer); color: var(--ink); border: 1px solid var(--line);
  }
  .banner.show { opacity: 1; }
  .banner.win { border-left: 4px solid var(--ok); }
  .banner.lose { border-left: 4px solid var(--err); }

  /* Right Sidebar (330px, Carbon dark layer) */
  #side {
    position: fixed; top: 48px; right: 0; bottom: 0; width: 330px;
    background: var(--layer); border-left: 1px solid var(--line);
    overflow-y: auto; z-index: 5;
  }
  .card { padding: 16px; border-bottom: 1px solid var(--line); }
  .card h3 { margin: 0 0 10px; font-size: 13px; font-weight: 600; color: var(--ink); letter-spacing: .2px; }
  .lead { margin: -4px 0 12px; font-size: 12px; color: var(--muted); line-height: 1.45; }

  .hero { display: grid; grid-template-columns: 1fr 1fr; border: 1px solid var(--line); }
  .hero > div { padding: 12px; }
  .hero > div:first-child { border-right: 1px solid var(--line); background: #1c1c1c; }
  .hero .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .4px; }
  .hero .v { font-size: 26px; font-weight: 500; line-height: 1.2; font-variant-numeric: tabular-nums; margin-top: 4px; }
  .hero .v.score { color: var(--yellow); }
  .hero .v.win { color: var(--ok); }

  .kv { display: grid; grid-template-columns: 1fr auto; font-size: 13px; margin-top: 10px; }
  .kv > span { padding: 6px 0; border-bottom: 1px solid var(--line); }
  .kv > span:nth-child(odd) { color: var(--muted); }
  .kv > span:nth-child(even) { color: var(--ink); font-weight: 500; font-variant-numeric: tabular-nums; text-align: right; }

  .legend { display: grid; gap: 8px; font-size: 12px; color: var(--muted); }
  .lg { display: flex; align-items: center; gap: 10px; }
  .sw { display: inline-block; width: 16px; height: 10px; flex: none; }

  details summary { cursor: pointer; font-size: 13px; font-weight: 600; color: var(--ink); }
  details p { font-size: 12px; line-height: 1.5; color: var(--muted); margin: 8px 0 0; }
  .f {
    font-family: "Cambria Math", "Times New Roman", serif; font-size: 13px;
    background: var(--layer-2); color: var(--ink); padding: 9px 10px;
    text-align: center; margin-top: 8px; border-left: 2px solid var(--acc);
  }

  /* Bottom Control Bar (56px) */
  #ctrl {
    position: fixed; left: 0; bottom: 0; right: 330px; height: 56px;
    padding: 0 16px; z-index: 5; background: var(--layer);
    border-top: 1px solid var(--line);
    display: flex; gap: 10px; align-items: center; overflow-x: auto;
  }
  #ctrl button {
    background: transparent; color: var(--acc-hi); border: 1px solid var(--acc-hi);
    border-radius: 0; padding: 0 12px; height: 32px;
    font: 400 13px "IBM Plex Sans", sans-serif; cursor: pointer; white-space: nowrap;
  }
  #ctrl button:hover { background: #1d2b45; }
  #ctrl button.on { background: var(--acc); border-color: var(--acc); color: #ffffff; }
  #ctrl button.warn { background: #3d2c0a; border-color: var(--yellow); color: var(--yellow); }
  #ctrl label {
    display: flex; align-items: center; gap: 8px; color: var(--muted);
    font-size: 12px; white-space: nowrap; margin-left: 4px;
  }
  #ctrl input[type="range"] { width: 96px; accent-color: var(--acc); cursor: pointer; }
  #ctrl select {
    background: var(--layer-2); color: var(--ink); border: 1px solid var(--line);
    border-radius: 0; height: 32px; padding: 0 10px; font: 400 13px "IBM Plex Sans", sans-serif;
    cursor: pointer;
  }
  #ctrl .v { color: var(--ink); font-weight: 600; min-width: 28px; font-variant-numeric: tabular-nums; }

  /* Carbon Leaderboard Modal */
  #lb-modal {
    position: fixed; inset: 0; background: rgba(0, 0, 0, 0.72);
    display: none; align-items: center; justify-content: center; z-index: 30;
  }
  #lb-modal.show { display: flex; }
  .lb-box {
    width: 560px; max-width: 94vw; max-height: 82vh; overflow: auto;
    background: var(--layer); border: 1px solid var(--line); border-top: 3px solid var(--acc);
  }
  .lb-hdr {
    display: flex; align-items: center; justify-content: space-between;
    padding: 14px 16px; border-bottom: 1px solid var(--line);
  }
  .lb-hdr h2 { margin: 0; font-size: 16px; font-weight: 600; }
  .lb-hdr button {
    background: transparent; color: var(--muted); border: 1px solid var(--line);
    padding: 4px 10px; cursor: pointer; font: 400 12px "IBM Plex Sans", sans-serif;
  }
  .lb-hdr button:hover { color: #fff; border-color: var(--acc-hi); }
  .lb-form {
    display: none; gap: 8px; padding: 12px 16px; background: var(--layer-2);
    border-bottom: 1px solid var(--line); align-items: center;
  }
  .lb-form.show { display: flex; }
  .lb-form input {
    flex: 1; height: 32px; padding: 0 10px; background: var(--layer); color: var(--ink);
    border: 1px solid var(--line); font: 400 13px "IBM Plex Sans", sans-serif; outline: none;
  }
  .lb-form input:focus { border-color: var(--acc-hi); }
  .lb-form button {
    height: 32px; padding: 0 14px; background: var(--acc); color: #fff; border: 0;
    font: 500 13px "IBM Plex Sans", sans-serif; cursor: pointer;
  }
  .lb-table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
  .lb-table th {
    background: var(--layer-2); color: var(--muted); font-weight: 500; font-size: 11px;
    text-transform: uppercase; letter-spacing: .4px; padding: 8px 12px; text-align: left;
  }
  .lb-table td { padding: 8px 12px; border-bottom: 1px solid var(--line); }
  .lb-table td.num, .lb-table th.num { text-align: right; }
  .lb-table .res-win { color: var(--ok); font-weight: 600; }
  .lb-table .res-loss { color: var(--err); }
  .lb-empty { padding: 24px 16px; text-align: center; color: var(--muted); font-size: 13px; }

  @media (max-width: 1024px) {
    #side { width: 270px; }
    #stage, #ctrl { right: 270px; }
  }
</style>
</head>
<body>
  <div id="top">
    <div id="brand">
      <h1>Pacmov</h1>
      <span>Cadenas de Markov · MA2004B</span>
    </div>
    <div id="nav-maps">
      <button id="map-originalClassic" class="on" onclick="changeLayout('originalClassic')">originalClassic</button>
      <button id="map-mediumClassic" onclick="changeLayout('mediumClassic')">mediumClassic</button>
      <button id="map-smallClassic" onclick="changeLayout('smallClassic')">smallClassic</button>
      <button id="map-generative" onclick="changeLayout('generative')">Generativo</button>
      <button onclick="newGenerativeMaze()">Nuevo mapa (G)</button>
    </div>
    <div id="vs-scoreboard">
      <span>1v1 EXPO:</span>
      <b class="hu">Humanos <span id="vs-hw">0</span></b>
      <span>—</span>
      <b class="ai"><span id="vs-aw">0</span> Pacmov</b>
    </div>
    <div id="live">
      <span class="dot"></span>
      <span>EN VIVO</span>
      <button onclick="toggleFullscreen()">Pantalla completa (F11)</button>
    </div>
  </div>

  <div id="stage">
    <div id="solo-wrap">
      <canvas id="board" class="board-cv"></canvas>
    </div>
    <div id="vs-wrap">
      <div class="vs-pane human">
        <div class="vs-hdr">
          <div class="who"><span>TÚ · HUMANO (IZQUIERDA)</span><span class="tag">Flechas / WASD · Blinky/Pinky/Inky/Clyde</span></div>
          <div class="meta">
            <span id="h-status"></span>
            <span id="h-food" class="fl">Puntos: 0</span>
            <span id="h-score" class="sc">0 pts</span>
          </div>
        </div>
        <div class="vs-body" id="body-human">
          <canvas id="board-human" class="board-cv"></canvas>
          <div id="intro-human" class="vs-intro">
            <div class="role">TÚ JUEGAS AQUÍ</div>
            <div class="sub">Flechas o WASD · Fantasmas Arcade (Blinky, Pinky, Inky, Clyde)</div>
            <div id="cd-human" class="num">3</div>
          </div>
        </div>
      </div>
      <div class="vs-pane ai">
        <div class="vs-hdr">
          <div class="who"><span>PACMOV · IA MARKOV (DERECHA)</span><span id="ai-ghost-tag" class="tag">Fantasmas: Aleatorios</span></div>
          <div class="meta">
            <span id="a-status"></span>
            <span id="a-food" class="fl">Puntos: 0</span>
            <span id="a-score" class="sc">0 pts</span>
          </div>
        </div>
        <div class="vs-body" id="body-ai">
          <canvas id="board-ai" class="board-cv"></canvas>
          <div id="intro-ai" class="vs-intro">
            <div class="role">PACMOV (IA MARKOV)</div>
            <div class="sub">Agente autónomo · Cadenas de Markov + BFS</div>
            <div id="cd-ai" class="num">3</div>
          </div>
        </div>
      </div>
    </div>
    <div id="banner" class="banner"></div>
  </div>

  <aside id="side">
    <section class="card">
      <h3>Desempeño en vivo</h3>
      <p class="lead">Toma de decisiones bajo incertidumbre sin redes neuronales ni entrenamiento previo.</p>
      <div class="hero">
        <div>
          <div class="k">Score actual</div>
          <div id="st-score" class="v score">0</div>
        </div>
        <div>
          <div class="k">Win rate</div>
          <div id="st-winrate" class="v win">0%</div>
        </div>
      </div>
      <div class="kv">
        <span>Partida en curso</span><span id="st-game">#1</span>
        <span>Victorias / Completadas</span><span id="st-wl">0 / 0</span>
        <span>Mejor puntaje</span><span id="st-best">0</span>
        <span>Puntaje promedio</span><span id="st-avg">0</span>
        <span>Modo de control</span><span id="st-mode">IA Markov</span>
        <span>Fantasmas (Pacmov)</span><span id="st-ghosts">Aleatorios</span>
      </div>
    </section>

    <section class="card">
      <h3>Capas del tablero</h3>
      <div class="legend">
        <div class="lg"><i class="sw" style="background:#f1c21b;border-radius:50%;width:12px;height:12px;margin:0 2px"></i>Pacman (agente autónomo o manual)</div>
        <div class="lg"><i class="sw" style="background:#dc2626"></i>Riesgo estocástico: P + 0.5P² + 0.25P³</div>
        <div class="lg"><i class="sw" style="background:#10b981"></i>Zona de caza (fantasma vulnerable)</div>
        <div class="lg"><i class="sw" style="background:#0033ff;height:3px"></i>Muros discretizados (grafo BFS)</div>
      </div>
    </section>

    <section class="card">
      <details open>
        <summary>Cómo decide el agente</summary>
        <p>Cada fantasma se modela como una Cadena de Markov sobre el grafo de casillas transitables. Las potencias P, P² y P³ (Chapman–Kolmogorov) estiman dónde puede aparecer en los próximos 3 turnos.</p>
        <div class="f">a* = argmax<sub>a</sub> E[U(s′)]</div>
        <div class="f">E[Riesgo] = −500 · Σ<sub>g</sub> (P + 0.5P² + 0.25P³)</div>
        <p>Las distancias a comida y cápsulas se calculan con BFS sobre el laberinto real. En modo <b>Generativo</b>, toda la matriz P y BFS se reconstruyen en &lt;70 ms.</p>
      </details>
    </section>
  </aside>

  <div id="ctrl">
    <button id="btn-pause" onclick="togglePause()">Pausa (Espacio)</button>
    <button id="btn-mode" onclick="toggleMode()">Modo 1v1: Humano vs IA (M)</button>
    <button id="btn-ghosts" onclick="toggleAiGhosts()">Fantasmas IA: Aleatorios (F)</button>
    <label>Dificultad
      <select id="sel-diff" onchange="setDifficulty(this.value)">
        <option value="easy">Fácil</option>
        <option value="normal" selected>Normal</option>
        <option value="hard">Difícil</option>
      </select>
    </label>
    <button id="btn-heat" class="on" onclick="toggleHeat()">Mapa de riesgo (H)</button>
    <button id="btn-audio" class="on" onclick="toggleAudio()">Audio: ON (V)</button>
    <button onclick="openLeaderboard()">Leaderboard (L)</button>
    <button onclick="restartGame()">Reiniciar (R)</button>
    <label>Velocidad
      <input id="rng-speed" type="range" min="3" max="25" value="10" oninput="setSpeed(this.value)" />
      <span id="lbl-speed" class="v">10×</span>
    </label>
  </div>

  <div id="lb-modal" onclick="if(event.target===this) closeLeaderboard()">
    <div class="lb-box">
      <div class="lb-hdr">
        <h2>Leaderboard Expo · 1v1</h2>
        <button onclick="closeLeaderboard()">Cerrar (Esc)</button>
      </div>
      <div id="lb-save-form" class="lb-form">
        <span id="lb-save-label" style="font-size:12px;color:var(--yellow);white-space:nowrap">Guardar puntaje:</span>
        <input id="lb-name" type="text" maxlength="16" placeholder="Tu nombre o iniciales..." onkeydown="if(event.key==='Enter') submitScore()" />
        <button onclick="submitScore()">Guardar</button>
      </div>
      <div id="lb-content"></div>
    </div>
  </div>

<script>
const canvasSolo = document.getElementById('board');
const canvasHuman = document.getElementById('board-human');
const canvasAi = document.getElementById('board-ai');
const soloWrap = document.getElementById('solo-wrap');
const bodyHuman = document.getElementById('body-human');
const bodyAi = document.getElementById('body-ai');

// Original 1980 arcade colors: Blinky (Red), Pinky (Pink), Inky (Cyan), Clyde (Orange)
const GHOST_COLORS = ['#ff0000', '#ffb8ff', '#00ffff', '#ffb852'];
const WALL_RADIUS = 0.15;

const wallCaches = {};

let state = null;
let lastTick = -1;
let tickStartMs = performance.now();
let tickDurationMs = 100;

// Classic Pac-Man audio engine
let audioEnabled = true;
let lastSfx = null;
let lastChompMs = 0;
const SFX = {
  start: new Audio('/sounds/pacman_beginning.wav'),
  chomp: new Audio('/sounds/pacman_chomp.wav'),
  capsule: new Audio('/sounds/pacman_eatfruit.wav'),
  eatghost: new Audio('/sounds/pacman_eatghost.wav'),
  win: new Audio('/sounds/pacman_extrapac.wav'),
  lose: new Audio('/sounds/pacman_death.wav'),
};
Object.values(SFX).forEach(a => { a.preload = 'auto'; a.volume = 0.55; });
SFX.chomp.volume = 0.35;

function playSound(name) {
  if (!audioEnabled || !SFX[name]) return;
  const now = performance.now();
  if (name === 'chomp') {
    if (now - lastChompMs < 240) return;
    lastChompMs = now;
  }
  try {
    const snd = SFX[name];
    snd.currentTime = 0;
    snd.play().catch(() => {});
  } catch (e) {}
}

function toggleAudio() {
  audioEnabled = !audioEnabled;
  const btn = document.getElementById('btn-audio');
  if (audioEnabled) {
    btn.textContent = 'Audio: ON (V)';
    btn.className = 'on';
    playSound('capsule');
  } else {
    btn.textContent = 'Audio: OFF (V)';
    btn.className = '';
    Object.values(SFX).forEach(a => { try { a.pause(); a.currentTime = 0; } catch (e) {} });
  }
}

async function postCmd(payload) {
  try {
    await fetch('/api/cmd', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
  } catch (e) {}
}

function blurActive() {
  if (document.activeElement && document.activeElement !== document.body) {
    document.activeElement.blur();
  }
}

function toggleMode() { blurActive(); postCmd({ cmd: 'toggle_vs' }); }
function toggleAiGhosts() { blurActive(); postCmd({ cmd: 'toggle_ai_ghosts' }); }
function setDifficulty(val) { blurActive(); postCmd({ cmd: 'difficulty', value: val }); }
function toggleHeat() { blurActive(); postCmd({ cmd: 'toggle_heatmap' }); }

let lbOpen = false;
function openLeaderboard() {
  blurActive();
  lbOpen = true;
  document.getElementById('lb-modal').classList.add('show');
  if (state) renderLeaderboard(state);
}
function closeLeaderboard() {
  lbOpen = false;
  document.getElementById('lb-modal').classList.remove('show');
  blurActive();
}
async function submitScore() {
  const inp = document.getElementById('lb-name');
  const name = inp.value.trim() || 'Visitante';
  await postCmd({ cmd: 'save_score', value: name });
  inp.value = '';
  pollState();
}
function renderLeaderboard(d) {
  const form = document.getElementById('lb-save-form');
  if (d.pending_save) {
    form.classList.add('show');
    document.getElementById('lb-save-label').textContent = `Último duelo (${d.pending_save.score} pts · ${d.pending_save.result}):`;
  } else {
    form.classList.remove('show');
  }
  const el = document.getElementById('lb-content');
  const rows = d.leaderboard || [];
  if (!rows.length) {
    el.innerHTML = '<div class="lb-empty">Aún no hay puntajes guardados. Juega un 1v1 (tecla M) y registra tu nombre aquí.</div>';
    return;
  }
  const diffLabel = { easy: 'Fácil', normal: 'Normal', hard: 'Difícil' };
  el.innerHTML = `<table class="lb-table"><thead><tr><th>#</th><th>Jugador</th><th>Mapa</th><th>Dif.</th><th>Res.</th><th class="num">Score</th></tr></thead><tbody>` +
    rows.map((r, i) => `<tr><td>${i + 1}</td><td><b>${r.name.replace(/</g,'&lt;')}</b></td><td>${r.map}</td><td>${diffLabel[r.difficulty] || r.difficulty}</td><td class="${r.result==='WIN'?'res-win':'res-loss'}">${r.result}</td><td class="num">${r.score}</td></tr>`).join('') +
    `</tbody></table>`;
}
function togglePause() { blurActive(); postCmd({ cmd: 'toggle_pause' }); }
function restartGame() { blurActive(); postCmd({ cmd: 'restart' }); }
function newGenerativeMaze() { blurActive(); postCmd({ cmd: 'layout', value: 'generative' }); }
function changeLayout(val) { blurActive(); postCmd({ cmd: 'layout', value: val }); }
function setSpeed(val) {
  document.getElementById('lbl-speed').textContent = val + '×';
  postCmd({ cmd: 'tps', value: Number(val) });
  blurActive();
}
function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

window.addEventListener('keydown', (e) => {
  if (document.activeElement && document.activeElement.tagName === 'INPUT') {
    if (e.key === 'Escape') closeLeaderboard();
    return;
  }
  if (e.key === 'Escape' && lbOpen) { closeLeaderboard(); return; }
  if (e.key === 'l' || e.key === 'L') { lbOpen ? closeLeaderboard() : openLeaderboard(); return; }
  if (e.key === 'h' || e.key === 'H') { toggleHeat(); return; }
  if (e.key === 'm' || e.key === 'M') { toggleMode(); return; }
  if (e.key === 'f' || e.key === 'F') { toggleAiGhosts(); return; }
  if (e.key === 'r' || e.key === 'R') { restartGame(); return; }
  if (e.key === 'g' || e.key === 'G') { newGenerativeMaze(); return; }
  if (e.key === 'v' || e.key === 'V') { toggleAudio(); return; }
  if (e.code === 'Space') { e.preventDefault(); togglePause(); return; }
  if (e.key === 'F11') { e.preventDefault(); toggleFullscreen(); return; }

  const dirMap = {
    ArrowUp: 'North', w: 'North', W: 'North',
    ArrowDown: 'South', s: 'South', S: 'South',
    ArrowLeft: 'West', a: 'West', A: 'West',
    ArrowRight: 'East', d: 'East', D: 'East'
  };
  if (dirMap[e.key]) {
    e.preventDefault();
    postCmd({ cmd: 'dir', value: dirMap[e.key] });
  }
});

let polling = false;
async function pollState() {
  if (polling) return;
  polling = true;
  try {
    const res = await fetch('/api/state', { cache: 'no-store' });
    const data = await res.json();
    if (data.tick !== lastTick) {
      lastTick = data.tick;
      tickStartMs = performance.now();
      tickDurationMs = Math.max(30, 1000 / Math.max(1, data.tps));
    }
    state = data;
    if (data.sfx) {
      if (lastSfx) {
        if (data.sfx.win > lastSfx.win) playSound('win');
        else if (data.sfx.lose > lastSfx.lose) playSound('lose');
        else if (data.sfx.start > lastSfx.start) playSound('start');
        else if (data.sfx.eatghost > lastSfx.eatghost) playSound('eatghost');
        else if (data.sfx.capsule > lastSfx.capsule) playSound('capsule');
        else if (data.sfx.chomp > lastSfx.chomp) playSound('chomp');
      }
      lastSfx = { ...data.sfx };
    }
    updateUI(data);
  } catch (e) {
  } finally {
    polling = false;
  }
}
setInterval(pollState, 33);
pollState();

function updateUI(d) {
  document.body.classList.toggle('vs', !!d.vs_mode);

  document.getElementById('st-score').textContent = d.score;
  document.getElementById('st-winrate').textContent = d.stats.win_rate + '%';
  document.getElementById('st-game').textContent = '#' + d.stats.game;
  document.getElementById('st-wl').textContent = `${d.stats.wins} / ${d.stats.completed}`;
  document.getElementById('st-best').textContent = d.stats.best_score;
  document.getElementById('st-avg').textContent = d.stats.avg_score;
  document.getElementById('st-mode').textContent = d.vs_mode ? '1v1 Split-Screen' : 'IA Markov';
  document.getElementById('st-ghosts').textContent = d.ai_arcade_ghosts ? 'Arcade Reales' : 'Aleatorios';

  const btnGhosts = document.getElementById('btn-ghosts');
  if (d.ai_arcade_ghosts) {
    btnGhosts.textContent = 'Fantasmas IA: Reales (F)';
    btnGhosts.className = 'warn';
  } else {
    btnGhosts.textContent = 'Fantasmas IA: Aleatorios (F)';
    btnGhosts.className = '';
  }
  const aiGhostTag = document.getElementById('ai-ghost-tag');
  if (aiGhostTag) {
    aiGhostTag.textContent = d.ai_arcade_ghosts ? 'Fantasmas: Arcade Reales' : 'Fantasmas: Aleatorios';
  }

  const rng = document.getElementById('rng-speed');
  if (Math.round(d.tps) !== Number(rng.value)) {
    rng.value = Math.round(d.tps);
    document.getElementById('lbl-speed').textContent = Math.round(d.tps) + '×';
  }

  const btnMode = document.getElementById('btn-mode');
  if (d.vs_mode) {
    btnMode.textContent = 'Salir de 1v1 (M)';
    btnMode.className = 'warn';
  } else {
    btnMode.textContent = 'Modo 1v1: Humano vs IA (M)';
    btnMode.className = '';
  }

  document.getElementById('btn-heat').className = d.heatmap ? 'on' : '';

  const btnPause = document.getElementById('btn-pause');
  btnPause.textContent = d.paused ? 'Reanudar (Espacio)' : 'Pausa (Espacio)';
  btnPause.className = d.paused ? 'warn' : '';

  ['originalClassic', 'mediumClassic', 'smallClassic', 'generative'].forEach(m => {
    const el = document.getElementById('map-' + m);
    if (el) el.className = (d.layout === m) ? 'on' : '';
  });

  if (d.vs_stats) {
    document.getElementById('vs-hw').textContent = d.vs_stats.human_wins;
    document.getElementById('vs-aw').textContent = d.vs_stats.ai_wins;
  }

  if (d.vs_mode && d.human) {
    document.getElementById('h-score').textContent = d.human.score + ' pts';
    document.getElementById('h-food').textContent = 'Puntos: ' + d.human.food_left;
    const hs = document.getElementById('h-status');
    hs.textContent = d.human.status === 'lose' ? 'ELIMINADO' : (d.human.status === 'win' ? 'GANÓ' : '');
    hs.className = d.human.status === 'lose' ? 'st-dead' : 'st-win';

    document.getElementById('a-score').textContent = d.score + ' pts';
    document.getElementById('a-food').textContent = 'Puntos: ' + d.food_left;
    const as = document.getElementById('a-status');
    as.textContent = d.ai_status === 'lose' ? 'ELIMINADO' : (d.ai_status === 'win' ? 'GANÓ' : '');
    as.className = d.ai_status === 'lose' ? 'st-dead' : 'st-win';
  }

  const showIntro = !!(d.vs_mode && d.countdown > 0 && !d.banner);
  document.getElementById('intro-human').classList.toggle('show', showIntro);
  document.getElementById('intro-ai').classList.toggle('show', showIntro);
  if (showIntro) {
    document.getElementById('cd-human').textContent = d.countdown;
    document.getElementById('cd-ai').textContent = d.countdown;
  }

  const selDiff = document.getElementById('sel-diff');
  if (selDiff && d.difficulty && selDiff.value !== d.difficulty) {
    selDiff.value = d.difficulty;
  }
  if (lbOpen) {
    renderLeaderboard(d);
  }

  const banner = document.getElementById('banner');
  if (d.banner) {
    banner.textContent = d.banner.text;
    banner.className = 'banner show ' + d.banner.type;
  } else {
    banner.className = 'banner';
  }
}

function fitCanvas(cv, container, W, H) {
  const sw = Math.max(120, container.clientWidth - 16);
  const sh = Math.max(120, container.clientHeight - 16);
  const cell = Math.floor(Math.min(sw / W, sh / H));
  const w = Math.max(120, cell * W);
  const h = Math.max(120, cell * H);
  if (cv.width !== w || cv.height !== h) {
    cv.width = w;
    cv.height = h;
  }
  return w / W;
}

function lerp(a, b, t) {
  if (Math.abs(b - a) > 2.5) return b;
  return a + (b - a) * t;
}

function drawGhost(c, cx, cy, r, color, scared, dir, now) {
  c.save();
  c.translate(cx, cy);
  const fill = scared > 0 ? (scared <= 5 && Math.floor(now / 120) % 2 === 0 ? '#e2e8f0' : '#2563eb') : color;
  c.fillStyle = fill;
  c.beginPath();
  c.arc(0, -r * 0.15, r * 0.88, Math.PI, 0, false);
  c.lineTo(r * 0.88, r * 0.82);
  const waves = 3;
  const step = (r * 1.76) / waves;
  for (let i = 0; i < waves; i++) {
    const x1 = r * 0.88 - (i + 0.5) * step;
    const x2 = r * 0.88 - (i + 1) * step;
    c.quadraticCurveTo(x1, r * 0.52, x2, r * 0.82);
  }
  c.closePath();
  c.fill();

  let dx = 0, dy = 0;
  if (dir === 'East') dx = r * 0.12;
  else if (dir === 'West') dx = -r * 0.12;
  else if (dir === 'North') dy = -r * 0.12;
  else if (dir === 'South') dy = r * 0.12;

  c.fillStyle = '#fff';
  c.beginPath();
  c.arc(-r * 0.3, -r * 0.2, r * 0.24, 0, Math.PI * 2);
  c.arc(r * 0.3, -r * 0.2, r * 0.24, 0, Math.PI * 2);
  c.fill();

  c.fillStyle = scared > 0 ? '#f8fafc' : '#0f172a';
  c.beginPath();
  c.arc(-r * 0.3 + dx, -r * 0.2 + dy, r * 0.12, 0, Math.PI * 2);
  c.arc(r * 0.3 + dx, -r * 0.2 + dy, r * 0.12, 0, Math.PI * 2);
  c.fill();
  c.restore();
}

function drawPacman(c, cx, cy, r, dir, now) {
  let angle = 0;
  if (dir === 'West') angle = Math.PI;
  else if (dir === 'North') angle = -Math.PI / 2;
  else if (dir === 'South') angle = Math.PI / 2;

  const mouth = (Math.sin(now * 0.022) * 0.5 + 0.5) * 0.34 * Math.PI + 0.04;
  c.save();
  c.translate(cx, cy);
  c.rotate(angle);
  c.fillStyle = '#facc15';
  c.beginPath();
  c.moveTo(0, 0);
  c.arc(0, 0, r * 0.9, mouth, Math.PI * 2 - mouth, false);
  c.closePath();
  c.fill();
  c.restore();
}

function getWallCache(walls, W, H, cell, layoutKey) {
  const key = `${W}x${H}@${cell.toFixed(2)}#${layoutKey}`;
  if (wallCaches[key]) return wallCaches[key];
  Object.keys(wallCaches).forEach(k => { if (!k.endsWith('#' + layoutKey)) delete wallCaches[k]; });
  const off = document.createElement('canvas');
  off.width = Math.round(W * cell);
  off.height = Math.round(H * cell);
  const wctx = off.getContext('2d');

  const isWall = (x, y) => (x >= 0 && x < W && y >= 0 && y < H) ? !!walls[x][y] : false;
  const R = WALL_RADIUS * cell;
  const half = 0.5 * cell;

  wctx.strokeStyle = '#0033ff';
  wctx.lineWidth = Math.max(2, cell * 0.085);
  wctx.lineCap = 'round';

  const line = (x1, y1, x2, y2) => { wctx.beginPath(); wctx.moveTo(x1, y1); wctx.lineTo(x2, y2); wctx.stroke(); };
  const arc = (cx, cy, r, s, e) => { wctx.beginPath(); wctx.arc(cx, cy, r, s, e, false); wctx.stroke(); };

  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      if (!walls[x][y]) continue;
      const sx = (x + 0.5) * cell;
      const sy = (H - 1 - y + 0.5) * cell;

      const w = isWall(x - 1, y), e = isWall(x + 1, y), n = isWall(x, y + 1), s = isWall(x, y - 1);
      const nw = isWall(x - 1, y + 1), sw = isWall(x - 1, y - 1), ne = isWall(x + 1, y + 1), se = isWall(x + 1, y - 1);

      if (!n && !e) arc(sx, sy, R, -Math.PI / 2, 0);
      if (n && !e) line(sx + R, sy, sx + R, sy - half);
      if (!n && e) line(sx, sy - R, sx + half, sy - R);
      if (n && e && !ne) {
        arc(sx + 2 * R, sy - 2 * R, R, Math.PI / 2, Math.PI);
        line(sx + 2 * R, sy - R, sx + half, sy - R);
        line(sx + R, sy - 2 * R, sx + R, sy - half);
      }

      if (!n && !w) arc(sx, sy, R, Math.PI, Math.PI * 1.5);
      if (n && !w) line(sx - R, sy, sx - R, sy - half);
      if (!n && w) line(sx, sy - R, sx - half, sy - R);
      if (n && w && !nw) {
        arc(sx - 2 * R, sy - 2 * R, R, 0, Math.PI / 2);
        line(sx - 2 * R, sy - R, sx - half, sy - R);
        line(sx - R, sy - 2 * R, sx - R, sy - half);
      }

      if (!s && !e) arc(sx, sy, R, 0, Math.PI / 2);
      if (s && !e) line(sx + R, sy, sx + R, sy + half);
      if (!s && e) line(sx, sy + R, sx + half, sy + R);
      if (s && e && !se) {
        arc(sx + 2 * R, sy + 2 * R, R, Math.PI, Math.PI * 1.5);
        line(sx + 2 * R, sy + R, sx + half, sy + R);
        line(sx + R, sy + 2 * R, sx + R, sy + half);
      }

      if (!s && !w) arc(sx, sy, R, Math.PI / 2, Math.PI);
      if (s && !w) line(sx - R, sy, sx - R, sy + half);
      if (!s && w) line(sx, sy + R, sx - half, sy + R);
      if (s && w && !sw) {
        arc(sx - 2 * R, sy + 2 * R, R, -Math.PI / 2, 0);
        line(sx - 2 * R, sy + R, sx - half, sy + R);
        line(sx - R, sy + 2 * R, sx - R, sy + half);
      }
    }
  }
  wallCaches[key] = off;
  return off;
}

function renderBoard(cv, container, boardData, showHeat, t, now) {
  const W = state.width, H = state.height;
  const cell = fitCanvas(cv, container, W, H);
  const c = cv.getContext('2d');

  c.fillStyle = '#000000';
  c.fillRect(0, 0, cv.width, cv.height);

  if (showHeat && boardData.risk) {
    for (const [gx, gy, intensity] of boardData.risk) {
      c.fillStyle = `rgba(210, 28, 20, ${(0.14 + intensity * 0.62).toFixed(3)})`;
      c.fillRect(gx * cell, (H - 1 - gy) * cell, cell, cell);
    }
    for (const [gx, gy, intensity] of boardData.hunt) {
      c.fillStyle = `rgba(16, 185, 129, ${(0.14 + intensity * 0.60).toFixed(3)})`;
      c.fillRect(gx * cell, (H - 1 - gy) * cell, cell, cell);
    }
  }

  c.drawImage(getWallCache(state.walls, W, H, cell, state.map_id), 0, 0);

  c.fillStyle = '#ffffff';
  const dotR = Math.max(2, cell * 0.11);
  for (const [fx, fy] of boardData.food) {
    c.beginPath();
    c.arc((fx + 0.5) * cell, (H - 1 - fy + 0.5) * cell, dotR, 0, Math.PI * 2);
    c.fill();
  }

  c.fillStyle = '#ffffff';
  const capR = Math.max(4, cell * 0.27);
  for (const [kx, ky] of boardData.capsules) {
    c.beginPath();
    c.arc((kx + 0.5) * cell, (H - 1 - ky + 0.5) * cell, capR, 0, Math.PI * 2);
    c.fill();
  }

  const agentR = cell * 0.48;
  const frozen = boardData.status && boardData.status !== 'playing';
  const it = frozen ? 1.0 : t;
  boardData.ghosts.forEach((g, idx) => {
    const gx = lerp(g.px, g.x, it);
    const gy = lerp(g.py, g.y, it);
    drawGhost(c, (gx + 0.5) * cell, (H - 1 - gy + 0.5) * cell, agentR, GHOST_COLORS[idx % GHOST_COLORS.length], g.scared, g.dir, now);
  });

  const px = lerp(boardData.pacman.px, boardData.pacman.x, it);
  const py = lerp(boardData.pacman.py, boardData.pacman.y, it);
  drawPacman(c, (px + 0.5) * cell, (H - 1 - py + 0.5) * cell, agentR, boardData.pacman.dir, now);
}

function render(now) {
  requestAnimationFrame(render);
  if (!state) return;
  const t = (state.paused || state.countdown > 0) ? 1.0 : Math.min(1.0, (now - tickStartMs) / tickDurationMs);

  const aiBoard = {
    pacman: state.pacman, ghosts: state.ghosts, food: state.food, capsules: state.capsules,
    risk: state.risk, hunt: state.hunt, status: state.ai_status
  };

  if (state.vs_mode && state.human) {
    renderBoard(canvasHuman, bodyHuman, state.human, false, t, now);
    renderBoard(canvasAi, bodyAi, aiBoard, state.heatmap, t, now);
  } else {
    renderBoard(canvasSolo, soloWrap, aiBoard, state.heatmap, t, now);
  }
}

requestAnimationFrame(render);
</script>
</body>
</html>
"""


def make_handler(engine: PacmovEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, obj, code=200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/state"):
                self._send_json(engine.get_snapshot())
            elif self.path.startswith("/sounds/"):
                fname = os.path.basename(self.path.split("?")[0])
                fpath = os.path.join(ROOT_DIR, "sounds", fname)
                if os.path.isfile(fpath) and fname.endswith(".wav"):
                    with open(fpath, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path == "/api/cmd":
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    msg = json.loads(raw.decode("utf-8"))
                except Exception:
                    msg = {}
                cmd = msg.get("cmd")
                if cmd == "toggle_vs":
                    engine.toggle_vs_mode()
                elif cmd == "toggle_ai_ghosts":
                    engine.toggle_ai_ghosts()
                elif cmd == "difficulty":
                    engine.set_difficulty(msg.get("value", "normal"))
                elif cmd == "save_score":
                    engine.submit_leaderboard(msg.get("value", "Visitante"))
                elif cmd == "restart":
                    engine.restart()
                elif cmd == "layout":
                    engine.set_layout(msg.get("value", "originalClassic"))
                else:
                    with engine.lock:
                        if cmd == "toggle_heatmap":
                            engine.show_heatmap = not engine.show_heatmap
                        elif cmd == "toggle_pause":
                            engine.paused = not engine.paused
                        elif cmd == "tps":
                            engine.tps = max(1.0, min(30.0, float(msg.get("value", 10))))
                        elif cmd == "dir":
                            engine.desired_dir = msg.get("value")
                self._send_json({"ok": True})
            else:
                self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Pacmov 60 FPS Web Kiosk")
    parser.add_argument("-l", "--layout", default="originalClassic", help="Layout name")
    parser.add_argument("-p", "--port", type=int, default=8765, help="HTTP port")
    parser.add_argument("--tps", type=float, default=10.0, help="Initial turns per second")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    engine = PacmovEngine(layout_name=args.layout, tps=args.tps)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine))
    url = f"http://127.0.0.1:{args.port}"
    print(f"Pacmov Expo Web Kiosk corriendo en {url} (Ctrl+C para salir)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor detenido.")
        server.server_close()


if __name__ == "__main__":
    main()
