from __future__ import annotations

import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import orjson

from brain import SquadBrain
from world import WorldState

HTML_PAGE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8"/>
<title>DatsEscape Live Radar</title>
<style>
  body { margin:0; background:#0d1117; color:#e6edf3; font-family:ui-monospace,Consolas,monospace; display:flex; height:100vh; overflow:hidden; }
  #left { flex:1; position:relative; }
  canvas { width:100%; height:100%; display:block; cursor:grab; }
  #hud { width:360px; background:#161b22; border-left:1px solid #30363d; padding:12px; overflow-y:auto; font-size:12px; }
  h2 { margin:0 0 8px 0; font-size:15px; color:#58a6ff; }
  h3 { margin:10px 0 5px 0; font-size:12px; color:#8b949e; text-transform:uppercase; }
  .stat { margin:3px 0; }
  .mouse-card { background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:7px; margin:5px 0; }
  .role { display:inline-block; padding:1px 5px; border-radius:4px; background:#1f6feb; color:#fff; font-size:11px; }
  .role-evac { background:#16a34a; }
  .role-kill { background:#dc2626; }
  .role-loot { background:#ca8a04; }
  .btn { background:#21262d; color:#c9d1d9; border:1px solid #30363d; padding:4px 8px; border-radius:4px; cursor:pointer; margin-right:4px; }
  .btn:hover { background:#30363d; }
  .legend { display:grid; grid-template-columns:1fr 1fr; gap:4px; background:#0d1117; border:1px solid #30363d; border-radius:6px; padding:7px; font-size:11px; }
  .leg-item { display:flex; align-items:center; gap:5px; }
  .dot { width:9px; height:9px; border-radius:50%; display:inline-block; flex-shrink:0; }
  .sq { width:9px; height:9px; display:inline-block; flex-shrink:0; }
</style>
</head>
<body>
<div id="left"><canvas id="c"></canvas></div>
<div id="hud">
  <h2>DatsEscape v5 — Live Radar</h2>
  <div style="margin-bottom:8px;">
    <button class="btn" onclick="fitMice()">К мышам</button>
    <button class="btn" onclick="fitAll()">Вся карта</button>
  </div>
  <div id="stats">Подключение к боту...</div>
  <h3>Легенда карты</h3>
  <div class="legend">
    <div class="leg-item"><span class="dot" style="background:#22c55e"></span>Наши мыши / выход</div>
    <div class="leg-item"><span class="dot" style="background:#ef4444"></span>Враги</div>
    <div class="leg-item"><span class="dot" style="background:#f97316"></span>Шар (-75 HP, 6 кл)</div>
    <div class="leg-item"><span class="sq" style="background:#c026d3"></span>Ловушка (люк/ТП)</div>
    <div class="leg-item"><span class="sq" style="background:#facc15"></span>Монеты (+15) / сыр</div>
    <div class="leg-item"><span class="sq" style="background:#38bdf8"></span>Сапоги / Пояс</div>
    <div class="leg-item"><span class="sq" style="background:#e879f9"></span>Мешок с лутом</div>
    <div class="leg-item"><span class="sq" style="background:#1e3a8a"></span>Спавн</div>
  </div>
  <h3>Отряд</h3>
  <div id="mice"></div>
</div>
<script>
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
let state = null;
let camX = 456, camY = 456, zoom = 2.5;
let dragging = false, lastX = 0, lastY = 0;
let autoFocused = false;

function resize(){ canvas.width = canvas.clientWidth; canvas.height = canvas.clientHeight; draw(); }
window.addEventListener('resize', resize);
resize();

canvas.addEventListener('mousedown', e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {
  if(!dragging) return;
  camX -= (e.clientX - lastX)/zoom;
  camY -= (e.clientY - lastY)/zoom;
  lastX = e.clientX; lastY = e.clientY;
  draw();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.18 : 1/1.18;
  zoom = Math.max(0.4, Math.min(24, zoom * factor));
  draw();
}, {passive:false});

function fitMice(){
  if(!state || !state.mice || !state.mice.length) return;
  let sx=0, sy=0;
  for(const m of state.mice){ sx+=m.x; sy+=m.y; }
  camX = sx/state.mice.length; camY = sy/state.mice.length;
  zoom = 4.5;
  draw();
}
function fitAll(){
  if(!state) return;
  camX = state.center[0]; camY = state.center[1];
  zoom = Math.min(canvas.width, canvas.height) / ((state.radius || 443) * 2.2);
  draw();
}

function w2s(x, y){
  return [(x - camX)*zoom + canvas.width/2, (y - camY)*zoom + canvas.height/2];
}

function draw(){
  ctx.fillStyle = '#0d1117';
  ctx.fillRect(0,0,canvas.width,canvas.height);
  if(!state || !state.center) return;

  const sz = Math.max(1, zoom);
  const [cx, cy] = w2s(state.center[0], state.center[1]);
  ctx.strokeStyle = 'rgba(88,166,255,0.22)';
  ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.arc(cx, cy, state.radius*zoom, 0, Math.PI*2); ctx.stroke();
  ctx.strokeStyle = 'rgba(88,166,255,0.12)';
  ctx.beginPath(); ctx.arc(cx, cy, state.radius*0.5*zoom, 0, Math.PI*2); ctx.stroke();

  ctx.fillStyle = '#1f2937';
  for(const p of state.cells){ const [sx, sy] = w2s(p[0], p[1]); ctx.fillRect(sx, sy, sz, sz); }
  ctx.fillStyle = '#2d3b4e';
  for(const p of state.vis){ const [sx, sy] = w2s(p[0], p[1]); ctx.fillRect(sx, sy, sz, sz); }
  ctx.fillStyle = '#4b5563';
  for(const p of state.walls){ const [sx, sy] = w2s(p[0], p[1]); ctx.fillRect(sx, sy, sz, sz); }
  ctx.fillStyle = '#1e3a8a';
  for(const p of state.spawns){ const [sx, sy] = w2s(p[0], p[1]); ctx.fillRect(sx, sy, sz, sz); }

  ctx.fillStyle = '#22c55e';
  ctx.beginPath(); ctx.arc(cx, cy, Math.max(5, zoom*1.8), 0, Math.PI*2); ctx.fill();

  const lootColors = {coin:'#facc15', cheese:'#fde047', boots:'#38bdf8', belt:'#34d399', armor:'#a78bfa', cap:'#f472b6', bag:'#e879f9'};
  for(const l of state.loot){
    const [sx, sy] = w2s(l[0], l[1]);
    ctx.fillStyle = lootColors[l[2]] || '#fff';
    ctx.fillRect(sx, sy, Math.max(3, sz), Math.max(3, sz));
  }
  ctx.fillStyle = '#c026d3';
  for(const t of state.traps){ const [sx, sy] = w2s(t[0], t[1]); ctx.fillRect(sx, sy, Math.max(3, sz), Math.max(3, sz)); }
  ctx.fillStyle = 'rgba(249,115,22,0.5)';
  for(const b of state.ball_danger){ const [sx, sy] = w2s(b[0], b[1]); ctx.fillRect(sx, sy, Math.max(3, sz), Math.max(3, sz)); }
  ctx.fillStyle = '#f97316';
  for(const b of state.balls){ const [sx, sy] = w2s(b[0], b[1]); ctx.beginPath(); ctx.arc(sx+sz/2, sy+sz/2, Math.max(4, sz*0.7), 0, Math.PI*2); ctx.fill(); }

  ctx.fillStyle = '#ef4444';
  for(const e of state.enemies){
    const [sx, sy] = w2s(e.x, e.y);
    ctx.beginPath(); ctx.arc(sx+sz/2, sy+sz/2, Math.max(3.5, sz*0.65), 0, Math.PI*2); ctx.fill();
  }

  for(const m of state.mice){
    if(m.goal){
      ctx.strokeStyle = 'rgba(56,189,248,0.28)';
      ctx.setLineDash([4,4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      const [mx, my] = w2s(m.x+0.5, m.y+0.5);
      const [gx, gy] = w2s(m.goal[0]+0.5, m.goal[1]+0.5);
      ctx.moveTo(mx, my); ctx.lineTo(gx, gy); ctx.stroke();
      ctx.setLineDash([]);
    }
    if(m.path && m.path.length){
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      const [mx, my] = w2s(m.x+0.5, m.y+0.5);
      ctx.moveTo(mx, my);
      for(const p of m.path){ const [px, py] = w2s(p[0]+0.5, p[1]+0.5); ctx.lineTo(px, py); }
      ctx.stroke();
    }
    const [sx, sy] = w2s(m.x, m.y);
    ctx.fillStyle = '#22c55e';
    ctx.beginPath(); ctx.arc(sx+sz/2, sy+sz/2, Math.max(4.5, sz*0.75), 0, Math.PI*2); ctx.fill();
  }
}

function roleClass(r){
  if(r.startsWith('EVAC')) return 'role role-evac';
  if(r.startsWith('DASH') || r.startsWith('DODGE')) return 'role role-kill';
  if(r.startsWith('LOOT')) return 'role role-loot';
  return 'role';
}

async function poll(){
  try {
    const r = await fetch('/state.json');
    if(r.ok){
      const data = await r.json();
      if(data && data.roundId){
        state = data;
        if(!autoFocused && state.mice && state.mice.length){ autoFocused = true; fitMice(); }
        document.getElementById('stats').innerHTML = `
          <div class="stat">Раунд: <b>${state.roundId}</b> | Ход: <b>${state.turnNo}</b> (осталось ~${state.turnsLeft})</div>
          <div class="stat">Счёт (оценка): <b>${state.score}</b> | Поход #${state.expId} (Вышли:${state.evac} Потери:${state.lost})</div>
          <div class="stat">Карта: <b>${state.knownCells}</b> кл | Мин. до центра: <b>${state.minDistCenter}</b> кл</div>
          <div class="stat">Лут: ${state.loot.length} | Враги: ${state.enemies.length} | Шары: ${state.balls.length}</div>
          <div class="stat">Расчёт: ${state.thinkMs.toFixed(0)} мс | Пинг: ${state.rttMs.toFixed(0)} мс</div>
        `;
        document.getElementById('mice').innerHTML = state.mice.map(m => `
          <div class="mouse-card">
            <div><b>${m.id.slice(0,6)}</b> <span class="${roleClass(m.role)}">${m.role}</span> <span style="float:right;color:#8b949e">R=${m.distC}</span></div>
            <div>Поз: (${m.x},${m.y}) ${m.facing} | HP: <b>${m.hp}</b> | Скор: ${m.speed}</div>
            <div>Монеты: <b>${m.coins}/${m.maxCoins}</b> | Сыр: ${m.cheese} | Иммун: ${m.imm}</div>
            <div>Шмот: Сап=${m.boots} Пояс=${m.belt} Брон=${m.armor} Кеп=${m.cap}</div>
          </div>
        `).join('');
        draw();
      }
    }
  } catch(e){}
  setTimeout(poll, 450);
}
poll();
</script>
</body>
</html>
""".encode("utf-8")


class LiveVisualizer:
    def __init__(self, port: int = 8765):
        self.port = port
        self._lock = threading.Lock()
        self._payload: bytes = b'{"roundId":""}'
        self._server: ThreadingHTTPServer | None = None

    def update(
        self,
        world: WorldState,
        brain: SquadBrain,
        turns_left: int,
        rtt_ms: float,
        think_ms: float,
    ) -> None:
        cells_list = list(world.known_cells)
        if len(cells_list) > 25000:
            step = max(2, len(cells_list) // 25000)
            cells_list = cells_list[::step]
        walls_list = list(world.known_walls)
        if len(walls_list) > 15000:
            step = max(2, len(walls_list) // 15000)
            walls_list = walls_list[::step]

        min_dc = 999
        if world.mice:
            min_dc = int(min(world.dist_to_center(m.x, m.y) for m in world.mice.values()))

        snap: dict[str, Any] = {
            "roundId": world.round_id,
            "turnNo": world.turn_no,
            "turnsLeft": turns_left,
            "score": world.estimated_score,
            "expId": world.expedition_id,
            "evac": world.expedition_evacuated,
            "lost": world.expedition_lost,
            "knownCells": len(world.known_cells),
            "minDistCenter": min_dc,
            "center": [world.center_x, world.center_y],
            "radius": world.radius_est,
            "rttMs": rtt_ms,
            "thinkMs": think_ms,
            "cells": [[x, y] for x, y in cells_list],
            "vis": [[x, y] for x, y in world.visible_cells],
            "walls": [[x, y] for x, y in walls_list],
            "spawns": [[x, y] for x, y in world.spawn_cells],
            "loot": [[it.x, it.y, it.kind] for it in world.loot.values()],
            "traps": [[t.x, t.y, t.trap_type] for t in world.known_traps.values()],
            "balls": [[b.x, b.y, b.facing] for b in world.balls],
            "ball_danger": [[x, y] for x, y in world.ball_danger_cells],
            "enemies": [
                {"x": e.x, "y": e.y, "hp": e.hp, "coins": e.coins, "facing": e.facing}
                for e in world.enemies.values()
            ],
            "mice": [
                {
                    "id": m.id,
                    "x": m.x,
                    "y": m.y,
                    "facing": m.facing,
                    "hp": m.hp,
                    "speed": m.speed,
                    "coins": m.coins,
                    "maxCoins": m.max_coins,
                    "cheese": m.cheese,
                    "imm": m.immunity_turns,
                    "cd": m.dash_cooldown,
                    "boots": m.boots,
                    "belt": m.belt,
                    "armor": m.armor,
                    "cap": m.cap,
                    "distC": int(world.dist_to_center(m.x, m.y)),
                    "role": brain.mouse_roles.get(m.id, "?"),
                    "goal": list(brain.mouse_goals[m.id]) if m.id in brain.mouse_goals else None,
                    "path": [[p[0], p[1]] for p in brain.last_paths.get(m.id, [])],
                }
                for m in world.mice.values()
            ],
        }
        raw = orjson.dumps(snap)
        with self._lock:
            self._payload = raw

    def start(self) -> None:
        viz = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/state.json":
                    with viz._lock:
                        body = viz._payload
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(HTML_PAGE)))
                    self.end_headers()
                    self.wfile.write(HTML_PAGE)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        t = threading.Thread(target=self._server.serve_forever, daemon=True)
        t.start()

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
