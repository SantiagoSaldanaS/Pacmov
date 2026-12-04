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
<title>Pacmov — Expo Ingeniería (Cadenas de Markov)</title>
<style>
  :root {
    --bg: #05070d;
    --panel: #0d1322;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --yellow: #facc15;
  }
  * { box-sizing: border-box; user-select: none; }
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    overflow: hidden;
    display: flex; flex-direction: column;
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 14px; flex-wrap: wrap;
  }
  .brand {
    display: flex; align-items: center; gap: 10px;
  }
  .brand h1 {
    margin: 0; font-size: 18px; letter-spacing: 0.5px; color: var(--yellow);
  }
  .brand .sub {
    font-size: 12px; color: var(--muted);
  }
  .stats {
    display: flex; align-items: center; gap: 18px; font-variant-numeric: tabular-nums;
  }
  .stat {
    display: flex; flex-direction: column; align-items: flex-end;
  }
  .stat .label { font-size: 10px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.6px; }
  .stat .val { font-size: 16px; font-weight: 700; color: #fff; }
  .stat .val.score { color: var(--yellow); }
  .stat .val.win { color: var(--green); }

  .stage {
    flex: 1; display: flex; align-items: center; justify-content: center;
    position: relative; overflow: hidden; padding: 10px;
  }
  canvas {
    display: block;
    background: #000;
    border-radius: 10px;
    box-shadow: 0 0 40px rgba(37, 99, 235, 0.22);
  }
  .banner {
    position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
    padding: 16px 32px; border-radius: 12px; font-size: 28px; font-weight: 800;
    letter-spacing: 1px; pointer-events: none; opacity: 0; transition: opacity 0.15s;
    backdrop-filter: blur(6px);
  }
  .banner.show { opacity: 1; }
  .banner.win { background: rgba(22, 163, 74, 0.88); color: #fff; border: 2px solid #86efac; }
  .banner.lose { background: rgba(220, 38, 38, 0.88); color: #fff; border: 2px solid #fca5a5; }

  .controls {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 18px; background: var(--panel); border-top: 1px solid var(--border);
    gap: 12px; flex-wrap: wrap;
  }
  .btn-group { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  button, select {
    background: #172033; color: var(--text); border: 1px solid #334155;
    padding: 6px 12px; border-radius: 7px; font-size: 13px; font-weight: 600;
    cursor: pointer; transition: all 0.15s;
  }
  button:hover, select:hover { background: #1e293b; border-color: var(--accent); }
  button.active-ai { background: #14532d; border-color: #22c55e; color: #bbf7d0; }
  button.active-manual { background: #0c4a6e; border-color: #38bdf8; color: #bae6fd; }
  button.active-heat { background: #7f1d1d; border-color: #ef4444; color: #fecaca; }
  button.active-pause { background: #78350f; border-color: #f59e0b; color: #fde68a; }

  .slider-wrap {
    display: flex; align-items: center; gap: 8px; font-size: 12px; color: var(--muted);
  }
  input[type="range"] { width: 110px; accent-color: var(--accent); cursor: pointer; }
  .legend {
    display: flex; align-items: center; gap: 14px; font-size: 12px; color: var(--muted);
  }
  .dot-leg { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 4px; vertical-align: middle; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <h1>PACMOV</h1>
      <span class="sub">Agente Autónomo · Cadenas de Markov (P + 0.5P² + 0.25P³) + BFS</span>
    </div>
    <div class="stats">
      <div class="stat"><span class="label">Score</span><span id="st-score" class="val score">0</span></div>
      <div class="stat"><span class="label">Partida</span><span id="st-game" class="val">#1</span></div>
      <div class="stat"><span class="label">Win Rate</span><span id="st-winrate" class="val win">0% (0/0)</span></div>
      <div class="stat"><span class="label">Mejor Score</span><span id="st-best" class="val">0</span></div>
    </div>
  </div>

  <div class="stage" id="stage">
    <canvas id="board"></canvas>
    <div id="banner" class="banner"></div>
  </div>

  <div class="controls">
    <div class="btn-group">
      <button id="btn-mode" onclick="toggleMode()">🤖 Modo: IA MARKOV (M)</button>
      <button id="btn-heat" class="active-heat" onclick="toggleHeat()">🔥 Mapa Riesgo (H)</button>
      <button id="btn-audio" class="active-ai" onclick="toggleAudio()">🔊 Audio: ON (V)</button>
      <button id="btn-pause" onclick="togglePause()">⏸ Pausa (Espacio)</button>
      <button onclick="restartGame()">🔄 Reiniciar (R)</button>
      <button onclick="newGenerativeMaze()">🎲 Nuevo Mapa (G)</button>
      <select id="sel-layout" onchange="changeLayout(this.value)">
        <option value="originalClassic">originalClassic</option>
        <option value="mediumClassic">mediumClassic</option>
        <option value="smallClassic">smallClassic</option>
        <option value="generative">🎲 Generativo (Aleatorio)</option>
      </select>
      <div class="slider-wrap">
        <span>Velocidad:</span>
        <input id="rng-speed" type="range" min="3" max="25" value="10" oninput="setSpeed(this.value)" />
        <span id="lbl-speed">10x</span>
      </div>
    </div>
    <div class="btn-group">
      <div class="legend">
        <span><i class="dot-leg" style="background:#dc2626"></i>Riesgo P+0.5P²+0.25P³</span>
        <span><i class="dot-leg" style="background:#10b981"></i>Caza (Vulnerable)</span>
      </div>
      <button onclick="toggleFullscreen()">⛶ Pantalla Completa (F11)</button>
    </div>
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
    btn.textContent = '🔊 Audio: ON (V)';
    btn.className = 'active-ai';
    playSound('capsule');
  } else {
    btn.textContent = '🔇 Audio: OFF (V)';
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
  document.getElementById('lbl-speed').textContent = val + 'x';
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
  document.getElementById('st-game').textContent = '#' + d.stats.game;
  document.getElementById('st-winrate').textContent = `${d.stats.win_rate}% (${d.stats.wins}/${d.stats.completed})`;
  document.getElementById('st-best').textContent = d.stats.best_score;

  const btnMode = document.getElementById('btn-mode');
  if (d.manual) {
    btnMode.textContent = '🎮 Modo: MANUAL (Flechas) (M)';
    btnMode.className = 'active-manual';
  } else {
    btnMode.textContent = '🤖 Modo: IA MARKOV (M)';
    btnMode.className = 'active-ai';
  }

  const btnHeat = document.getElementById('btn-heat');
  btnHeat.className = d.heatmap ? 'active-heat' : '';

  const btnPause = document.getElementById('btn-pause');
  btnPause.textContent = d.paused ? '▶ Reanudar (Espacio)' : '⏸ Pausa (Espacio)';
  btnPause.className = d.paused ? 'active-pause' : '';

  const sel = document.getElementById('sel-layout');
  if (sel.value !== d.layout) sel.value = d.layout;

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
  const sw = stage.clientWidth - 20;
  const sh = stage.clientHeight - 20;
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
  if (Math.abs(b - a) > 2.5) return b; // teleport/reset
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

  // Eyes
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
  // Canvas angles are clockwise from +X (0=E, PI/2=S, PI=W, 3PI/2=N)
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

      // NE quadrant (screen: +x, -y)
      if (!n && !e) {
        arc(sx, sy, R, -Math.PI / 2, 0);
      }
      if (n && !e) {
        line(sx + R, sy, sx + R, sy - half);
      }
      if (!n && e) {
        line(sx, sy - R, sx + half, sy - R);
      }
      if (n && e && !ne) {
        arc(sx + 2 * R, sy - 2 * R, R, Math.PI / 2, Math.PI);
        line(sx + 2 * R, sy - R, sx + half, sy - R);
        line(sx + R, sy - 2 * R, sx + R, sy - half);
      }

      // NW quadrant (screen: -x, -y)
      if (!n && !w) {
        arc(sx, sy, R, Math.PI, Math.PI * 1.5);
      }
      if (n && !w) {
        line(sx - R, sy, sx - R, sy - half);
      }
      if (!n && w) {
        line(sx, sy - R, sx - half, sy - R);
      }
      if (n && w && !nw) {
        arc(sx - 2 * R, sy - 2 * R, R, 0, Math.PI / 2);
        line(sx - 2 * R, sy - R, sx - half, sy - R);
        line(sx - R, sy - 2 * R, sx - R, sy - half);
      }

      // SE quadrant (screen: +x, +y)
      if (!s && !e) {
        arc(sx, sy, R, 0, Math.PI / 2);
      }
      if (s && !e) {
        line(sx + R, sy, sx + R, sy + half);
      }
      if (!s && e) {
        line(sx, sy + R, sx + half, sy + R);
      }
      if (s && e && !se) {
        arc(sx + 2 * R, sy + 2 * R, R, Math.PI, Math.PI * 1.5);
        line(sx + 2 * R, sy + R, sx + half, sy + R);
        line(sx + R, sy + 2 * R, sx + R, sy + half);
      }

      // SW quadrant (screen: -x, +y)
      if (!s && !w) {
        arc(sx, sy, R, Math.PI / 2, Math.PI);
      }
      if (s && !w) {
        line(sx - R, sy, sx - R, sy + half);
      }
      if (!s && w) {
        line(sx, sy + R, sx - half, sy + R);
      }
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

  // Pure classic black background
  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  // 1. Markov Heatmap (risk & hunt)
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

  // 2. Classic CS188 continuous rounded blue walls (cached offscreen)
  buildWallCache(state.walls, W, H, cell, state.map_id);
  ctx.drawImage(wallCacheCanvas, 0, 0);

  // 3. Food dots (classic white)
  ctx.fillStyle = '#ffffff';
  const dotR = Math.max(2, cell * 0.11);
  for (const [fx, fy] of state.food) {
    const cx = (fx + 0.5) * cell;
    const cy = (H - 1 - fy + 0.5) * cell;
    ctx.beginPath();
    ctx.arc(cx, cy, dotR, 0, Math.PI * 2);
    ctx.fill();
  }

  // 4. Power capsules (classic white)
  ctx.fillStyle = '#ffffff';
  const capR = Math.max(4, cell * 0.27);
  for (const [kx, ky] of state.capsules) {
    const cx = (kx + 0.5) * cell;
    const cy = (H - 1 - ky + 0.5) * cell;
    ctx.beginPath();
    ctx.arc(cx, cy, capR, 0, Math.PI * 2);
    ctx.fill();
  }

  // 5. Ghosts (smoothly interpolated)
  const agentR = cell * 0.48;
  state.ghosts.forEach((g, idx) => {
    const gx = lerp(g.px, g.x, t);
    const gy = lerp(g.py, g.y, t);
    const cx = (gx + 0.5) * cell;
    const cy = (H - 1 - gy + 0.5) * cell;
    drawGhost(cx, cy, agentR, GHOST_COLORS[idx % GHOST_COLORS.length], g.scared, g.dir, now);
  });

  // 6. Pacman (smoothly interpolated)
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
