"""Pygame front end: watch the agent work and drive it live.

Left: the warehouse grid (shelves, one-way aisle, dock, packing station,
congestion, orders coloured by CSP tote, the A* path, the drone and its trail).
Right: what each component decided this turn (MDP/Q, Bayes' net, CSP, A*,
game tree, VPI) plus the score and the live event feed from the logging hooks.

Keys
  SPACE play/pause    RIGHT step    LEFT step back    UP/DOWN speed
  R restart           1/2/3 easy/medium/hard          P policy (MDP/Q)
  G game (expectimax/alpha-beta)   I inspection (VPI/never/always)
  [ / ] downtime cost -/+ $1       S save screenshot   ESC quit
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import pygame

from sim.episode import RunConfig

from .session import DIFFICULTIES, GAMES, INSPECTIONS, POLICIES, Session

CELL = 40
GRID_X, GRID_Y = 20, 70
PANEL_W = 470
SPEEDS = (1, 2, 4, 8, 16, 32)          # turns per second

# palette
BG = (245, 246, 248)
INK = (33, 37, 41)
MUTED = (110, 117, 125)
GRIDLINE = (222, 226, 230)
FLOOR = (255, 255, 255)
SHELF = (73, 80, 87)
ONE_WAY = (231, 240, 255)
DOCK = (46, 160, 67)
PACK = (31, 111, 235)
CONGEST = (240, 140, 0)
PATH = (31, 111, 235)
GAME = (137, 87, 229)
GOOD = (46, 160, 67)
BAD = (207, 34, 46)
WARN = (191, 135, 0)
TOTE_COLOURS = [(217, 95, 2), (117, 112, 179), (231, 41, 138), (27, 158, 119),
                (102, 166, 30), (166, 118, 29), (230, 171, 2)]
BATTERY_COLOURS = {0: BAD, 1: WARN, 2: (102, 166, 30), 3: GOOD}

ZONES = {"D": "DOCK", "T": "TRANSIT", "P": "PICK"}
BATTERY_NAMES = ["EMPTY", "LOW", "MEDIUM", "HIGH"]
QUEUE_NAMES = ["EMPTY", "SHORT", "LONG"]
SIGNALS = {"HandlingRoughness": "rough handling", "WeightScaleDeviation": "scale deviation",
           "BarcodeScanFail": "barcode fail", "MotorTempHigh": "motor hot"}


def tote_colour(tote: str) -> Tuple[int, int, int]:
    if tote.startswith("solo"):
        return (150, 150, 150)
    try:
        return TOTE_COLOURS[(int(tote.lstrip("T")) - 1) % len(TOTE_COLOURS)]
    except ValueError:
        return (150, 150, 150)


def decode_state(code: str) -> str:
    b, z, q, c = code.split("-")
    return (f"battery {BATTERY_NAMES[int(b[1])]}, zone {ZONES[z]}, "
            f"queue {QUEUE_NAMES[int(q[1])]}, congestion {'HIGH' if c == 'C1' else 'LOW'}")


class Viewer:
    def __init__(self, session: Session, headless: bool = False):
        self.s = session
        rows, cols = session.layout.rows, session.layout.cols
        self.grid_w, self.grid_h = cols * CELL, rows * CELL
        self.w = GRID_X + self.grid_w + 20 + PANEL_W
        self.h = max(GRID_Y + self.grid_h + 70, 760)
        pygame.init()
        self.screen = pygame.Surface((self.w, self.h)) if headless \
            else pygame.display.set_mode((self.w, self.h))
        if not headless:
            pygame.display.set_caption("Warehouse drone picker - live agent view")
        self.f_title = pygame.font.SysFont("arial", 22, bold=True)
        self.f_head = pygame.font.SysFont("arial", 15, bold=True)
        self.f = pygame.font.SysFont("arial", 14)
        self.f_small = pygame.font.SysFont("arial", 12)
        self.f_big = pygame.font.SysFont("arial", 26, bold=True)
        self.playing = False
        self.speed_i = 2
        self.message = ""
        self.buttons: List[Tuple[pygame.Rect, str, str]] = []

    # --- helpers -------------------------------------------------------------
    def cell_rect(self, cell) -> pygame.Rect:
        r, c = cell
        return pygame.Rect(GRID_X + c * CELL, GRID_Y + r * CELL, CELL, CELL)

    def centre(self, cell) -> Tuple[int, int]:
        return self.cell_rect(cell).center

    def text(self, s, pos, font=None, colour=INK):
        img = (font or self.f).render(str(s), True, colour)
        self.screen.blit(img, pos)
        return img.get_width()

    # --- drawing -------------------------------------------------------------
    def draw(self) -> None:
        fr = self.s.frame
        self.screen.fill(BG)
        self.draw_header(fr)
        self.draw_grid(fr)
        self.draw_panel(fr)
        self.draw_controls()

    def draw_header(self, fr) -> None:
        cfg = self.s.cfg
        self.text("Automated warehouse: drone picker", (GRID_X, 14), self.f_title)
        status = "PLAYING" if self.playing else "PAUSED"
        if self.s.finished and self.s.at_live_edge:
            status = "EPISODE OVER"
        sub = (f"{cfg.difficulty.upper()}  |  policy {cfg.policy.upper()}  |  game {cfg.game}  |  "
               f"inspection {cfg.inspection}  |  downtime ${cfg.downtime_cost:.0f}  |  "
               f"{status}  |  {SPEEDS[self.speed_i]} turns/s")
        self.text(sub, (GRID_X, 44), self.f, MUTED)

    def draw_grid(self, fr) -> None:
        lay = self.s.layout
        for r in range(lay.rows):
            for c in range(lay.cols):
                rect = self.cell_rect((r, c))
                colour = FLOOR
                if (r, c) in lay.blocked_cells:
                    colour = SHELF
                elif (r, c) in lay.one_way_edges:
                    colour = ONE_WAY
                pygame.draw.rect(self.screen, colour, rect)
                pygame.draw.rect(self.screen, GRIDLINE, rect, 1)
                if (r, c) in lay.one_way_edges and (r, c) not in lay.blocked_cells:
                    cx, cy = rect.center        # northbound arrow
                    pygame.draw.polygon(self.screen, (150, 180, 230),
                                        [(cx, cy - 8), (cx - 6, cy + 2), (cx + 6, cy + 2)])
        for cell, colour in ((lay.charging_cell, DOCK), (lay.packing_cell, PACK)):
            pygame.draw.rect(self.screen, colour, self.cell_rect(cell))
        if fr is None:
            return

        for cell in fr["congested"]:
            rect = self.cell_rect(cell).inflate(-4, -4)
            pygame.draw.rect(self.screen, CONGEST, rect, border_radius=4)
            pygame.draw.line(self.screen, (255, 255, 255), rect.topleft, rect.bottomright, 3)
            pygame.draw.line(self.screen, (255, 255, 255), rect.topright, rect.bottomleft, 3)

        # orders, coloured by the tote the CSP put them in; the current trip is outlined
        for o in fr["pending"]:
            rect = self.cell_rect(o["cell"]).inflate(-12, -12)
            pygame.draw.rect(self.screen, tote_colour(o["tote"]), rect, border_radius=3)
            if fr["trip_tote"] and o["tote"] == fr["trip_tote"]:
                pygame.draw.rect(self.screen, INK, rect.inflate(6, 6), 2, border_radius=4)
            img = self.f_small.render(str(o["id"]), True, (255, 255, 255))
            self.screen.blit(img, img.get_rect(center=rect.center))

        # A* path to the target
        path = fr["path"]
        if len(path) > 1:
            pts = [self.centre(fr["robot_before"])] + [self.centre(p) for p in path[1:]]
            pygame.draw.lines(self.screen, PATH, False, pts, 3)
        if fr["target"] != fr["robot"]:
            pygame.draw.circle(self.screen, PATH, self.centre(fr["target"]), CELL // 2 - 3, 2)

        for cell, label in ((lay.charging_cell, "DOCK"), (lay.packing_cell, "PACK")):
            img = self.f_small.render(label, True, (255, 255, 255))
            self.screen.blit(img, img.get_rect(midtop=self.cell_rect(cell).midtop).move(0, 2))

        # trail
        trail = fr["trail"]
        for i, cell in enumerate(trail[:-1]):
            alpha = int(60 + 150 * i / max(1, len(trail)))
            pygame.draw.circle(self.screen, (alpha, alpha, 255 - alpha // 3), self.centre(cell), 3)

        # drone
        cx, cy = self.centre(fr["robot"])
        bucket = int(fr["state"][1])
        if fr["game"]:
            pygame.draw.circle(self.screen, GAME, (cx, cy), CELL // 2 + 4, 3)
        pygame.draw.circle(self.screen, BATTERY_COLOURS[bucket], (cx, cy), CELL // 2 - 5)
        pygame.draw.circle(self.screen, INK, (cx, cy), CELL // 2 - 5, 2)
        if fr["carrying"]:
            badge = (cx + 12, cy - 12)
            pygame.draw.circle(self.screen, INK, badge, 8)
            img = self.f_small.render(str(len(fr["carrying"])), True, (255, 255, 255))
            self.screen.blit(img, img.get_rect(center=badge))
        if fr["died"]:
            self.text("BATTERY DIED - towed", (cx - 60, cy - 36), self.f_head, BAD)

        # legend
        y = GRID_Y + self.grid_h + 10
        x = GRID_X
        for colour, label in ((SHELF, "shelf"), (ONE_WAY, "one-way aisle"), (CONGEST, "congested"),
                              (TOTE_COLOURS[0], "order (colour = CSP tote)"), (PATH, "A* path"),
                              (GAME, "game tree active")):
            pygame.draw.rect(self.screen, colour, (x, y + 2, 14, 14))
            x += 20 + self.text(label, (x + 20, y), self.f_small, MUTED) + 16

    def section(self, x, y, title, colour=INK) -> int:
        self.text(title, (x, y), self.f_head, colour)
        pygame.draw.line(self.screen, GRIDLINE, (x, y + 20), (x + PANEL_W - 30, y + 20))
        return y + 26

    def bar(self, x, y, w, frac, colour, h=10):
        pygame.draw.rect(self.screen, GRIDLINE, (x, y, w, h), border_radius=3)
        pygame.draw.rect(self.screen, colour, (x, y, max(0, int(w * min(1, frac))), h), border_radius=3)

    def draw_panel(self, fr) -> None:
        x = GRID_X + self.grid_w + 30
        y = 74
        if fr is None:
            return
        tot = fr["total_orders"]
        self.text(f"Turn {fr['t']} / 300", (x, y), self.f_big)
        self.text(f"net utility {fr['net_utility']:.0f}", (x + 210, y + 6), self.f_head,
                  GOOD if fr["net_utility"] >= 0 else BAD)
        y += 34
        self.text(f"delivered on time {fr['delivered_on_time']}, late {fr['delivered_late']}, "
                  f"of {tot} orders  |  reward this turn {fr['reward']:+.0f}", (x, y), self.f_small, MUTED)
        y += 18
        self.sparkline(x, y, PANEL_W - 30, 28, fr["utility_history"])
        y += 36

        # MDP / Q
        y = self.section(x, y, f"High-level policy ({self.s.cfg.policy.upper()})")
        w = self.text(fr["action"].upper(), (x, y - 2), self.f_big, PACK)
        note = "re-decided this turn" if fr["decided"] else "continuing action"
        if fr["override"]:
            note = "SAFETY OVERRIDE: battery EMPTY -> RECHARGE"
        self.text(note, (x + w + 12, y + 6), self.f_small, BAD if fr["override"] else MUTED)
        y += 30
        self.text(f"state {fr['state']}: {decode_state(fr['state'])}", (x, y), self.f_small)
        y += 18
        self.text("battery", (x, y), self.f_small, MUTED)
        frac = fr["battery"] / fr["battery_capacity"]
        self.bar(x + 55, y + 3, 200, frac, BATTERY_COLOURS[int(fr["state"][1])])
        self.text(f"{100 * frac:.0f}%", (x + 262, y), self.f_small, MUTED)
        y += 24

        # Bayes belief + search
        y = self.section(x, y, "Bayes' net belief  |  A* search")
        self.text(f"P(conveyor jam) = {fr['p_jam']:.2f}", (x, y), self.f_small)
        self.bar(x + 130, y + 3, 90, fr["p_jam"], BAD)
        self.text("motor HOT" if fr["motor_hot"] else "motor normal", (x + 230, y), self.f_small,
                  BAD if fr["motor_hot"] else MUTED)
        y += 18
        plen = max(0, len(fr["path"]) - 1)
        self.text(f"target {tuple(fr['target'])}, path {plen} steps"
                  + ("" if plen or fr["target"] == fr["robot"] else " (blocked, waiting)"),
                  (x, y), self.f_small)
        y += 24

        # CSP
        y = self.section(x, y, "CSP tote packing")
        csp = fr["last_csp"]
        totes = {}
        for o in fr["pending"]:
            totes.setdefault(o["tote"], []).append(o["id"])
        if not totes:
            self.text("no pending orders", (x, y), self.f_small, MUTED)
            y += 18
        cx = x
        for tote in sorted(totes):
            label = f"{tote}: {','.join(map(str, sorted(totes[tote])))}"
            img = self.f_small.render(label, True, (255, 255, 255))
            rect = pygame.Rect(cx, y, img.get_width() + 10, 18)
            if rect.right > x + PANEL_W - 30:
                cx, y = x, y + 22
                rect.topleft = (cx, y)
            pygame.draw.rect(self.screen, tote_colour(tote), rect, border_radius=4)
            self.screen.blit(img, (rect.x + 5, rect.y + 2))
            cx = rect.right + 6
        y += 22 if totes else 0
        if csp:
            self.text(f"last solve at turn {csp['t']}; orders left out (cannot make deadline): "
                      f"{csp['excluded']}", (x, y), self.f_small, MUTED)
        else:
            self.text("initial solve at turn 0", (x, y), self.f_small, MUTED)
        y += 24

        # game tree
        y = self.section(x, y, f"Game tree ({self.s.cfg.game})")
        g = fr["last_game"]
        if g is None:
            self.text("not used yet (runs when congestion is within 2 cells)", (x, y), self.f_small, MUTED)
        else:
            stale = " (last call)" if g.get("stale") else " (this turn)"
            diff = "overrode A*" if g["astar_move"] and tuple(g["move"]) != tuple(g["astar_move"]) \
                else "agreed with A*"
            self.text(f"move {tuple(g['move'])}, {diff}; {g['nodes']} nodes, {g['pruned']} pruned{stale}",
                      (x, y), self.f_small, MUTED if g.get("stale") else GAME)
        y += 24

        # VPI
        y = self.section(x, y, "Package inspection (VPI gate)")
        p = fr["last_package"]
        if p is None:
            self.text("no package delivered yet", (x, y), self.f_small, MUTED)
            y += 18
        else:
            ev = ", ".join(SIGNALS.get(k, k) for k, v in p["evidence"].items() if v) or "none"
            self.text(f"order {p['order']} ({'on time' if p['on_time'] else 'late'})  sensor signals: {ev}",
                      (x, y), self.f_small)
            y += 17
            gate = "INSPECT" if p["inspected"] else "skip camera"
            self.text(f"P(damaged)={p['p_damaged']:.2f}  VPI=${p['vpi']:.2f} vs downtime "
                      f"${self.s.cfg.downtime_cost:.0f} -> {gate}", (x, y), self.f_small,
                      GAME if p["inspected"] else INK)
            y += 17
            truth = "damaged" if p["damaged"] else "fine"
            self.text(f"-> {p['action'].upper()} (item was {truth}), utility {p['utility']:+.0f}",
                      (x, y), self.f_small,
                      GOOD if (p["action"] == "ship") != p["damaged"] else BAD)
            y += 18
        y += 6

        # event feed
        y = self.section(x, y, "Event log (logging hooks)")
        shown = []
        for fr_i in range(self.s.index, -1, -1):
            for e in reversed(self.s.frames[fr_i]["events"]):
                shown.append(e)
            if len(shown) >= 6:
                break
        for e in shown[:6]:
            self.text(f"t={e['step']:>3}  {e['component']:<6} {e['event']}", (x, y), self.f_small, MUTED)
            y += 15

    def sparkline(self, x, y, w, h, values) -> None:
        pygame.draw.rect(self.screen, FLOOR, (x, y, w, h))
        if len(values) < 2:
            return
        lo, hi = min(0.0, min(values)), max(1.0, max(values))
        n = 300
        pts = [(x + int(w * i / (n - 1)), y + h - int(h * (v - lo) / (hi - lo))) for i, v in enumerate(values)]
        pygame.draw.lines(self.screen, PACK, False, pts, 2)

    def draw_controls(self) -> None:
        self.buttons = []
        y = self.h - 44
        x = GRID_X
        for label, key in (("Play/Pause [space]", "play"), ("< Back", "back"), ("Step >", "step"),
                           ("Restart [R]", "restart"), ("Difficulty [1-3]", "difficulty"),
                           ("Policy [P]", "policy"), ("Game [G]", "game"), ("Inspection [I]", "inspection")):
            img = self.f_small.render(label, True, INK)
            rect = pygame.Rect(x, y, img.get_width() + 16, 26)
            pygame.draw.rect(self.screen, FLOOR, rect, border_radius=5)
            pygame.draw.rect(self.screen, GRIDLINE, rect, 1, border_radius=5)
            self.screen.blit(img, img.get_rect(center=rect.center))
            self.buttons.append((rect, key, label))
            x = rect.right + 8
        self.text("UP/DOWN speed   [ ] downtime cost   S screenshot   ESC quit"
                  + (f"   |   {self.message}" if self.message else ""), (x + 6, y + 6), self.f_small, MUTED)

    # --- input ---------------------------------------------------------------
    def act(self, key: str) -> bool:
        s = self.s
        if key == "play":
            self.playing = not self.playing
        elif key == "step":
            self.playing = False
            s.step_forward()
        elif key == "back":
            self.playing = False
            s.step_back()
        elif key == "restart":
            s.restart(s.cfg)
        elif key == "difficulty":
            s.cycle("difficulty", DIFFICULTIES)
            self.resize()
        elif key == "policy":
            s.cycle("policy", POLICIES)
        elif key == "game":
            s.cycle("game", GAMES)
        elif key == "inspection":
            s.cycle("inspection", INSPECTIONS)
        elif key == "quit":
            return False
        return True

    def resize(self) -> None:
        pass   # every difficulty uses the same 15 x 15 grid

    def handle_key(self, k) -> bool:
        s = self.s
        keymap = {pygame.K_SPACE: "play", pygame.K_RIGHT: "step", pygame.K_LEFT: "back",
                  pygame.K_r: "restart", pygame.K_p: "policy", pygame.K_g: "game",
                  pygame.K_i: "inspection", pygame.K_ESCAPE: "quit", pygame.K_q: "quit"}
        if k in keymap:
            return self.act(keymap[k])
        if k in (pygame.K_1, pygame.K_2, pygame.K_3):
            s.change(difficulty=DIFFICULTIES[k - pygame.K_1])
        elif k == pygame.K_UP:
            self.speed_i = min(len(SPEEDS) - 1, self.speed_i + 1)
        elif k == pygame.K_DOWN:
            self.speed_i = max(0, self.speed_i - 1)
        elif k == pygame.K_LEFTBRACKET:
            s.change(downtime_cost=max(0.0, s.cfg.downtime_cost - 1))
        elif k == pygame.K_RIGHTBRACKET:
            s.change(downtime_cost=s.cfg.downtime_cost + 1)
        elif k == pygame.K_s:
            out = Path("results/viz")
            out.mkdir(parents=True, exist_ok=True)
            path = out / f"screenshot_{s.cfg.difficulty}_t{s.frame['t']:03d}.png"
            pygame.image.save(self.screen, str(path))
            self.message = f"saved {path}"
        return True

    def run(self) -> None:
        clock = pygame.time.Clock()
        acc = 0.0
        running = True
        while running:
            dt = clock.tick(60) / 1000.0
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    running = self.handle_key(ev.key)
                elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    for rect, key, _ in self.buttons:
                        if rect.collidepoint(ev.pos):
                            running = self.act(key)
            if self.playing:
                acc += dt
                period = 1.0 / SPEEDS[self.speed_i]
                while acc >= period:
                    acc -= period
                    if not self.s.step_forward():
                        self.playing = False
                        acc = 0.0
                        break
            else:
                acc = 0.0
            self.draw()
            pygame.display.flip()
        pygame.quit()


# --- offline exports (backup for the demo) -----------------------------------
def render_frames(cfg: RunConfig, turns: Optional[int] = None):
    """Yield (turn, pygame.Surface) for each turn, without opening a window."""
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    session = Session(cfg)
    viewer = Viewer(session, headless=True)
    viewer.playing = True
    while True:
        viewer.draw()
        yield session.frame["t"], viewer.screen
        if (turns is not None and session.frame["t"] + 1 >= turns) or not session.step_forward():
            break


def save_gif(cfg: RunConfig, path: str | Path, turns: int = 300, every: int = 3,
             fps: int = 8, still_at: Optional[int] = None) -> Path:
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = []
    still_path = None
    for t, surf in render_frames(cfg, turns):
        if still_at is not None and t == still_at:
            still_path = path.with_name(path.stem + f"_t{t:03d}.png")
            pygame.image.save(surf, str(still_path))
        if t % every == 0:
            raw = pygame.image.tobytes(surf, "RGB")
            img = Image.frombytes("RGB", surf.get_size(), raw)
            images.append(img.resize((img.width * 3 // 4, img.height * 3 // 4)).quantize(colors=128))
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0,
                   optimize=True)
    return path
