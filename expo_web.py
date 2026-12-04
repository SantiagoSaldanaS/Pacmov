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


class PacmovEngine:
    def __init__(self, layout_name="originalClassic", tps=10.0):
        self.lock = threading.Lock()
        self.layout_name = layout_name
        self.tps = float(tps)
        self.paused = False
        self.manual_mode = False
        self.desired_dir = None
        self.last_manual_dir = "Stop"
        self.show_heatmap = True

        self.games_completed = 0
        self.wins = 0
        self.losses = 0
        self.total_score = 0.0
        self.best_score = -999999
        self.sfx = {"start": 0, "chomp": 0, "capsule": 0, "eatghost": 0, "win": 0, "lose": 0}

        self.tick_id = 0
        self.map_id = 0
        self.last_tick_time = time.time()
        self.prev_pacman = None
        self.prev_ghosts = []
        self.banner = None
        self.banner_until = 0.0

        self.agent = MarkovAgent()
        self.walls_grid = []
        self.width = 0
        self.height = 0
        self.state = None
        self.ghosts = []
        self.rules = pacman_mod.ClassicGameRules(30)
        self.rules.quiet = True

        self._reset_game(rebuild_agent=True)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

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
        self.last_manual_dir = "Stop"
        self.desired_dir = None
        self.sfx["start"] += 1
        self.map_id += 1
        self.tick_id += 1
        self.last_tick_time = time.time()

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

    def _choose_pacman_action(self):
        legal = self.state.get_legal_actions(0)
        if not self.manual_mode:
            return self.agent.get_action(self.state)
        if self.desired_dir and self.desired_dir in legal:
            self.last_manual_dir = self.desired_dir
            return self.desired_dir
        if self.last_manual_dir in legal:
            return self.last_manual_dir
        return "Stop" if "Stop" in legal else legal[0]

    def _step_once(self):
        now = time.time()
        if self.banner is not None:
            if now >= self.banner_until:
                self.banner = None
                self._reset_game(rebuild_agent=False)
            return

        px, py = self.state.get_pacman_position()
        self.prev_pacman = [float(px), float(py)]
        self.prev_ghosts = [[float(g.get_position()[0]), float(g.get_position()[1])] for g in self.state.get_ghost_states()]
        prev_food_cnt = self.state.get_num_food()
        prev_cap_cnt = len(self.state.get_capsules())
        prev_score = self.state.get_score()

        # 1. Pacman move
        action = self._choose_pacman_action()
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
                "capsules": capsules,
                "risk": risk_cells,
                "hunt": hunt_cells,
                "score": int(self.state.get_score()),
                "paused": self.paused,
                "manual": self.manual_mode,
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
  canvas#board { display: block; background: #000000; }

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
  #ctrl .v { color: var(--ink); font-weight: 600; min-width: 28px; font-variant-numeric: tabular-nums; }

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
    <div id="live">
      <span class="dot"></span>
      <span>EN VIVO</span>
      <button onclick="toggleFullscreen()">Pantalla completa (F11)</button>
    </div>
  </div>

  <div id="stage">
    <canvas id="board"></canvas>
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
    <button id="btn-mode" class="on" onclick="toggleMode()">IA Markov (M)</button>
    <button id="btn-heat" class="on" onclick="toggleHeat()">Mapa de riesgo (H)</button>
    <button id="btn-audio" class="on" onclick="toggleAudio()">Audio: ON (V)</button>
    <button onclick="restartGame()">Reiniciar (R)</button>
    <label>Velocidad
      <input id="rng-speed" type="range" min="3" max="25" value="10" oninput="setSpeed(this.value)" />
      <span id="lbl-speed" class="v">10×</span>
    </label>
  </div>

<script>
const canvas = document.getElementById('board');
const ctx = canvas.getContext('2d');
const stage = document.getElementById('stage');

const GHOST_COLORS = ['#0033ff', '#ff6600', '#00d9c0', '#ffaa00'];
const WALL_RADIUS = 0.15;

let wallCacheCanvas = document.createElement('canvas');
let wallCacheKey = '';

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

function toggleMode() { postCmd({ cmd: 'toggle_manual' }); }
function toggleHeat() { postCmd({ cmd: 'toggle_heatmap' }); }
function togglePause() { postCmd({ cmd: 'toggle_pause' }); }
function restartGame() { postCmd({ cmd: 'restart' }); }
function newGenerativeMaze() { postCmd({ cmd: 'layout', value: 'generative' }); }
function changeLayout(val) { postCmd({ cmd: 'layout', value: val }); }
function setSpeed(val) {
  document.getElementById('lbl-speed').textContent = val + '×';
  postCmd({ cmd: 'tps', value: Number(val) });
}
function toggleFullscreen() {
  if (!document.fullscreenElement) {
    document.documentElement.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

window.addEventListener('keydown', (e) => {
  if (e.key === 'h' || e.key === 'H') { toggleHeat(); return; }
  if (e.key === 'm' || e.key === 'M') { toggleMode(); return; }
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
  document.getElementById('st-score').textContent = d.score;
  document.getElementById('st-winrate').textContent = d.stats.win_rate + '%';
  document.getElementById('st-game').textContent = '#' + d.stats.game;
  document.getElementById('st-wl').textContent = `${d.stats.wins} / ${d.stats.completed}`;
  document.getElementById('st-best').textContent = d.stats.best_score;
  document.getElementById('st-avg').textContent = d.stats.avg_score;
  document.getElementById('st-mode').textContent = d.manual ? 'Manual (Flechas)' : 'IA Markov';

  const btnMode = document.getElementById('btn-mode');
  if (d.manual) {
    btnMode.textContent = 'Manual: Flechas (M)';
    btnMode.className = 'warn';
  } else {
    btnMode.textContent = 'IA Markov (M)';
    btnMode.className = 'on';
  }

  document.getElementById('btn-heat').className = d.heatmap ? 'on' : '';

  const btnPause = document.getElementById('btn-pause');
  btnPause.textContent = d.paused ? 'Reanudar (Espacio)' : 'Pausa (Espacio)';
  btnPause.className = d.paused ? 'warn' : '';

  ['originalClassic', 'mediumClassic', 'smallClassic', 'generative'].forEach(m => {
    const el = document.getElementById('map-' + m);
    if (el) el.className = (d.layout === m) ? 'on' : '';
  });

  const banner = document.getElementById('banner');
  if (d.banner) {
    banner.textContent = d.banner.text;
    banner.className = 'banner show ' + d.banner.type;
  } else {
    banner.className = 'banner';
  }
}

function resizeCanvas() {
  if (!state) return;
  const sw = stage.clientWidth - 24;
  const sh = stage.clientHeight - 24;
  const cell = Math.floor(Math.min(sw / state.width, sh / state.height));
  const w = Math.max(200, cell * state.width);
  const h = Math.max(200, cell * state.height);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}
window.addEventListener('resize', resizeCanvas);

function lerp(a, b, t) {
  if (Math.abs(b - a) > 2.5) return b;
  return a + (b - a) * t;
}

function drawGhost(cx, cy, r, color, scared, dir, now) {
  ctx.save();
  ctx.translate(cx, cy);
  const fill = scared > 0 ? (scared <= 5 && Math.floor(now / 120) % 2 === 0 ? '#e2e8f0' : '#2563eb') : color;
  ctx.fillStyle = fill;
  ctx.beginPath();
  ctx.arc(0, -r * 0.15, r * 0.88, Math.PI, 0, false);
  ctx.lineTo(r * 0.88, r * 0.82);
  const waves = 3;
  const step = (r * 1.76) / waves;
  for (let i = 0; i < waves; i++) {
    const x1 = r * 0.88 - (i + 0.5) * step;
    const x2 = r * 0.88 - (i + 1) * step;
    ctx.quadraticCurveTo(x1, r * 0.52, x2, r * 0.82);
  }
  ctx.closePath();
  ctx.fill();

  let dx = 0, dy = 0;
  if (dir === 'East') dx = r * 0.12;
  else if (dir === 'West') dx = -r * 0.12;
  else if (dir === 'North') dy = -r * 0.12;
  else if (dir === 'South') dy = r * 0.12;

  ctx.fillStyle = '#fff';
  ctx.beginPath();
  ctx.arc(-r * 0.3, -r * 0.2, r * 0.24, 0, Math.PI * 2);
  ctx.arc(r * 0.3, -r * 0.2, r * 0.24, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = scared > 0 ? '#f8fafc' : '#0f172a';
  ctx.beginPath();
  ctx.arc(-r * 0.3 + dx, -r * 0.2 + dy, r * 0.12, 0, Math.PI * 2);
  ctx.arc(r * 0.3 + dx, -r * 0.2 + dy, r * 0.12, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();
}

function drawPacman(cx, cy, r, dir, now) {
  let angle = 0;
  if (dir === 'West') angle = Math.PI;
  else if (dir === 'North') angle = -Math.PI / 2;
  else if (dir === 'South') angle = Math.PI / 2;

  const mouth = (Math.sin(now * 0.022) * 0.5 + 0.5) * 0.34 * Math.PI + 0.04;
  ctx.save();
  ctx.translate(cx, cy);
  ctx.rotate(angle);
  ctx.fillStyle = '#facc15';
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.arc(0, 0, r * 0.9, mouth, Math.PI * 2 - mouth, false);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function buildWallCache(walls, W, H, cell, layoutKey) {
  const key = `${W}x${H}@${cell}#${layoutKey}`;
  if (wallCacheKey === key) return;
  wallCacheKey = key;
  wallCacheCanvas.width = canvas.width;
  wallCacheCanvas.height = canvas.height;
  const wctx = wallCacheCanvas.getContext('2d');
  wctx.clearRect(0, 0, wallCacheCanvas.width, wallCacheCanvas.height);

  const isWall = (x, y) => (x >= 0 && x < W && y >= 0 && y < H) ? !!walls[x][y] : false;
  const R = WALL_RADIUS * cell;
  const half = 0.5 * cell;

  wctx.strokeStyle = '#0033ff';
  wctx.lineWidth = Math.max(2, cell * 0.085);
  wctx.lineCap = 'round';

  const line = (x1, y1, x2, y2) => {
    wctx.beginPath();
    wctx.moveTo(x1, y1);
    wctx.lineTo(x2, y2);
    wctx.stroke();
  };
  const arc = (cx, cy, r, startRad, endRad) => {
    wctx.beginPath();
    wctx.arc(cx, cy, r, startRad, endRad, false);
    wctx.stroke();
  };

  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) {
      if (!walls[x][y]) continue;
      const sx = (x + 0.5) * cell;
      const sy = (H - 1 - y + 0.5) * cell;

      const w = isWall(x - 1, y);
      const e = isWall(x + 1, y);
      const n = isWall(x, y + 1);
      const s = isWall(x, y - 1);
      const nw = isWall(x - 1, y + 1);
      const sw = isWall(x - 1, y - 1);
      const ne = isWall(x + 1, y + 1);
      const se = isWall(x + 1, y - 1);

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
}

function render(now) {
  requestAnimationFrame(render);
  if (!state) return;
  resizeCanvas();

  const W = state.width, H = state.height;
  const cell = canvas.width / W;
  const t = state.paused ? 1.0 : Math.min(1.0, (now - tickStartMs) / tickDurationMs);

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  if (state.heatmap) {
    for (const [gx, gy, intensity] of state.risk) {
      const px = gx * cell;
      const py = (H - 1 - gy) * cell;
      ctx.fillStyle = `rgba(210, 28, 20, ${(0.14 + intensity * 0.62).toFixed(3)})`;
      ctx.fillRect(px, py, cell, cell);
    }
    for (const [gx, gy, intensity] of state.hunt) {
      const px = gx * cell;
      const py = (H - 1 - gy) * cell;
      ctx.fillStyle = `rgba(16, 185, 129, ${(0.14 + intensity * 0.60).toFixed(3)})`;
      ctx.fillRect(px, py, cell, cell);
    }
  }

  buildWallCache(state.walls, W, H, cell, state.map_id);
  ctx.drawImage(wallCacheCanvas, 0, 0);

  ctx.fillStyle = '#ffffff';
  const dotR = Math.max(2, cell * 0.11);
  for (const [fx, fy] of state.food) {
    const cx = (fx + 0.5) * cell;
    const cy = (H - 1 - fy + 0.5) * cell;
    ctx.beginPath();
    ctx.arc(cx, cy, dotR, 0, Math.PI * 2);
    ctx.fill();
  }

  ctx.fillStyle = '#ffffff';
  const capR = Math.max(4, cell * 0.27);
  for (const [kx, ky] of state.capsules) {
    const cx = (kx + 0.5) * cell;
    const cy = (H - 1 - ky + 0.5) * cell;
    ctx.beginPath();
    ctx.arc(cx, cy, capR, 0, Math.PI * 2);
    ctx.fill();
  }

  const agentR = cell * 0.48;
  state.ghosts.forEach((g, idx) => {
    const gx = lerp(g.px, g.x, t);
    const gy = lerp(g.py, g.y, t);
    const cx = (gx + 0.5) * cell;
    const cy = (H - 1 - gy + 0.5) * cell;
    drawGhost(cx, cy, agentR, GHOST_COLORS[idx % GHOST_COLORS.length], g.scared, g.dir, now);
  });

  const px = lerp(state.pacman.px, state.pacman.x, t);
  const py = lerp(state.pacman.py, state.pacman.y, t);
  drawPacman((px + 0.5) * cell, (H - 1 - py + 0.5) * cell, agentR, state.pacman.dir, now);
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
                with engine.lock:
                    if cmd == "toggle_manual":
                        engine.manual_mode = not engine.manual_mode
                    elif cmd == "toggle_heatmap":
                        engine.show_heatmap = not engine.show_heatmap
                    elif cmd == "toggle_pause":
                        engine.paused = not engine.paused
                    elif cmd == "tps":
                        engine.tps = max(1.0, min(30.0, float(msg.get("value", 10))))
                    elif cmd == "dir":
                        engine.desired_dir = msg.get("value")
                if cmd == "restart":
                    engine.restart()
                elif cmd == "layout":
                    engine.set_layout(msg.get("value", "originalClassic"))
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
