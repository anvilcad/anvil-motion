"""The run loop: MuJoCo steps, motion-study forces, firmware co-simulation, checks.

Motion owns the clock (CONTRACT 51.6). Each physics step of dt:

  1. read the provider inputs (seat angles, reactions, points, pins, reactor state)
  2. evaluate the study: algebraic quantities, state derivatives, apply values
  3. act: torques and forces through mj_applyFT, friction bounds as frictionloss,
     inputs to the emulated parts
  4. mj_step; advance the study's states (RK4) and reactors (Cantera)
  5. step the coupled firmware by dt and read its pins
  6. record; stream a frame about 30 times a second

Energy balance: the change of kinetic + potential energy against the integral of
(applied + constraint + passive) power. Ideal joints do no work, so what remains is
the integrator's own error, which is the point of the check.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

import mujoco
import numpy as np

from .model import Built, joint_sign
from .spatial import Pose
from .study import Compiled, eval_requirement, rk4

CHECKS_VERSION = 1
_EQ = int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
STORE_MAX = 20000  # samples kept per stored series and for playback poses; checks use every step
VALUES_BUDGET = 400 * 2 ** 20  # bytes of full-rate value arrays one run may hold
Notify = Callable[[str, dict], Awaitable[None]]


class RunError(Exception):
    def __init__(self, message: str, kind: str = "solver"):
        super().__init__(message)
        self.kind = kind


# ------------------------------------------------------------------ seat access

class SeatIO:
    """Reads and acts on one seat, tree joint or loop closure alike."""

    def __init__(self, built: Built, seat: dict):
        m = built.model
        self.m = m
        self.id = seat["id"]
        self.kind = seat["kind"]
        jid = seat.get("joint", self.id)  # an old id is an alias of the stable one (seats._stable_id)
        jm = built.joints[jid]
        self.loop = jm.loop
        self.eq = list(jm.eq)
        self.ba = built.body_of[seat["a"]]
        self.bb = built.body_of[seat["b"]]
        self.radius = seat.get("radius") or 0.0
        sign = joint_sign(built, jid) * float(seat.get("alias_sign", 1.0))
        self.rot = self.trans = None  # (qpos adr, dof adr, sign)
        for j in jm.mj_joints:
            t = int(m.jnt_type[j])
            slot = (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), sign)
            if t == int(mujoco.mjtJoint.mjJNT_HINGE):
                self.rot = slot
            elif t == int(mujoco.mjtJoint.mjJNT_SLIDE):
                self.trans = slot
            elif t == int(mujoco.mjtJoint.mjJNT_BALL):
                self.ball = slot
        # The seat axis, fixed in body a.
        fr = Pose.from_dict(seat["frame"])
        ra = built.rest[seat["a"]]
        self.axis_a = ra.inv().rot(fr.rot([0, 0, 1]))
        self.origin_a = ra.inv().apply(fr.p)
        self.dofs = [int(m.jnt_dofadr[j]) + k for j in jm.mj_joints
                     for k in range({0: 6, 1: 3, 2: 1, 3: 1}[int(m.jnt_type[j])])]

    def axis(self, d) -> np.ndarray:
        return d.xmat[self.ba].reshape(3, 3) @ self.axis_a

    def origin(self, d) -> np.ndarray:
        return d.xpos[self.ba] + d.xmat[self.ba].reshape(3, 3) @ self.origin_a

    def value(self, d, fn: str) -> float:
        if fn in ("angle", "omega"):
            q, v, s = self.rot
            return s * (d.qpos[q] if fn == "angle" else d.qvel[v])
        if fn in ("pos", "vel"):
            q, v, s = self.trans
            return s * (d.qpos[q] if fn == "pos" else d.qvel[v])
        if fn == "reaction":
            return self.reaction(d)
        raise KeyError(fn)

    def reaction(self, d) -> float:
        """Constraint force magnitude, minus its component along a free translation."""
        if self.loop:
            f = np.zeros(3)
            # Connect rows come in triples per equality; their forces are the reaction vector.
            rows = [k for k in range(d.nefc) if d.efc_type[k] == mujoco.mjtConstraint.mjCNSTR_EQUALITY
                    and d.efc_id[k] in self.eq]
            for i in range(0, len(rows) - 2, 3):
                f += d.efc_force[rows[i:i + 3]]
            return float(np.linalg.norm(f))
        f = d.cfrc_int[self.bb][3:].copy()
        if self.kind in ("slider", "cylindrical"):
            ax = self.axis(d)
            f -= np.dot(f, ax) * ax
        return float(np.linalg.norm(f))

    def torque(self, d, tau: float) -> None:
        t = tau * self.axis(d)
        p = self.origin(d)
        mujoco.mj_applyFT(self.m, d, np.zeros(3), t, p, self.bb, d.qfrc_applied)
        mujoco.mj_applyFT(self.m, d, np.zeros(3), -t, p, self.ba, d.qfrc_applied)

    def force(self, d, F: float) -> None:
        f = F * self.axis(d)
        p = self.origin(d)
        mujoco.mj_applyFT(self.m, d, f, np.zeros(3), p, self.bb, d.qfrc_applied)
        mujoco.mj_applyFT(self.m, d, -f, np.zeros(3), p, self.ba, d.qfrc_applied)

    def friction(self, bound: float, dof: str) -> bool:
        if self.loop:
            return False
        b = max(0.0, float(bound))
        if self.kind == "ball":
            for k in self.dofs:
                self.m.dof_frictionloss[k] = b
            return True
        slot = self.rot if dof == "rot" else self.trans
        if slot is None:
            return False
        self.m.dof_frictionloss[slot[1]] = b
        return True


def _point(d, built: Built, inst: str, local) -> tuple[np.ndarray, int]:
    bid = built.body_of[inst]
    if local is None:
        return d.xipos[bid].copy(), bid  # centre of mass
    return d.xpos[bid] + d.xmat[bid].reshape(3, 3) @ np.asarray(local, float), bid


def _point_vel(m, d, bid: int, p: np.ndarray) -> np.ndarray:
    jac = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jac, None, p, bid)
    return jac @ d.qvel


# ------------------------------------------------------------------ reactors

class ReactorBlock:
    """A Cantera ideal-gas reactor whose volume follows the mechanism (operator split:
    adiabatic volume work and heat loss, then kinetics at constant volume)."""

    def __init__(self, spec: dict, params: dict):
        import ruamel.yaml  # noqa: F401  must precede cantera on CPython 3.14 (anvil-lang chem.py)
        import cantera as ct
        from anvil_lang import chem
        self.ct = ct
        self.id = spec["id"]
        init = spec.get("initial", {})
        mix = chem.mixture_from({"name": self.id, "mechanism": spec.get("mechanism", "gri30.yaml"),
                                 "composition": init.get("composition", init.get("X", "")), "basis": init.get("basis", "mole"),
                                 "T": init.get("T", "293.15 K"), "p": init.get("p", "1 atm")}, params)
        self.gas = mix.solution()
        self.r = None
        self.net = None
        self.cite = {"mechanism": mix.mechanism, "meta": mix.meta}

    def start(self, V0: float):
        if V0 <= 0:
            raise RunError(f"reactor {self.id}: initial volume {V0} m^3 is not positive", "validation")
        ct = self.ct
        self.r = ct.IdealGasReactor(self.gas, volume=V0, clone=False)
        amb = ct.Solution(self.gas.source) if hasattr(self.gas, "source") else ct.Solution("gri30.yaml")
        self.env = ct.Reservoir(amb, clone=False)
        self._vdot = 0.0
        self._q = 0.0
        self.wall = ct.Wall(self.r, self.env, A=1.0)
        self.wall.velocity = lambda t: self._vdot
        self.wall.heat_flux = lambda t: self._q
        self.net = ct.ReactorNet([self.r])
        self.t = 0.0
        self._steps = 0
        self.frozen_steps = 0
        self._probe = ct.Solution(self.gas.source) if hasattr(self.gas, "source") else None
        self._frozen = False

    def state(self) -> dict:
        if self.r is None:  # before start(): the initial mixture; its volume is not known yet
            return {"p": self.gas.P, "T": self.gas.T, "V": 0.0}
        ph = self.r.phase  # "thermo" is deprecated after Cantera 3.2
        return {"p": ph.P, "T": ph.T, "V": self.r.volume}

    # Coupling the volume to the gas, and what each choice measured (gri30, 0.05 ms steps):
    # - reacting gas: a Cantera Wall whose velocity lands the reactor on the mechanism's volume
    #   each step. Accurate (dt/2 within 0.6 %) but ~1 ms per step: every change of velocity makes
    #   CVODES restart. Splitting the kinetics off at a coarser interval was slower (2.4 ms, a
    #   reinitialise per call) AND wrong (dt/2 differed by 61 %), so it is not used;
    # - gas at chemical equilibrium (inert, or burned out): nothing reacts, so the step is the
    #   exact isentrope (entropy held, new volume) minus the heat lost: no CVODES, microseconds.
    #   A first-order p dV update drifted 4 % over an 8x expansion; the isentrope is exact.
    EQ_EVERY = 50
    EQ_TOL = 1e-6

    def step(self, V_new: float, Q_loss: float, dt: float):
        if V_new <= 0:
            raise RunError(f"reactor {self.id}: volume went to {V_new} m^3", "solver")
        self.t += dt
        if self._steps % self.EQ_EVERY == 0:
            frozen = self._at_equilibrium()
            if self._frozen and not frozen:  # back to kinetics: CVODES starts from the current state
                self.r.syncState()
                self.net.reinitialize()
                self.net.time  # noqa: B018
            self._frozen = frozen
        self._steps += 1
        if self._frozen:
            self.frozen_steps += 1
            ph = self.r.phase
            m = self.r.mass
            ph.SV = ph.entropy_mass, V_new / m
            if Q_loss:
                ph.UV = ph.int_energy_mass - Q_loss * dt / m, V_new / m
            self.r.volume = V_new
            self.r.syncState()
            self._t_frozen = self.t
            return
        self._vdot = (V_new - self.r.volume) / dt
        self._q = Q_loss
        if getattr(self, "_t_frozen", None) is not None:  # resume the integrator's clock where physics is
            self.net.reinitialize()
            self._clock = self.net.time - (self.t - dt)
            self._t_frozen = None
        self.net.advance(self.t + getattr(self, "_clock", 0.0))

    def _at_equilibrium(self) -> bool:
        if self._probe is None:
            return False
        ph = self.r.phase
        self._probe.TDY = ph.T, ph.density, ph.Y
        x0 = self._probe.X.copy()
        try:
            self._probe.equilibrate("UV")
        except Exception:
            return False
        return float(abs(self._probe.X - x0).max()) < self.EQ_TOL


# ------------------------------------------------------------------ circuits link

class CircuitsLink:
    """Lockstep co-simulation with circuitsd (CONTRACT 51.6)."""

    def __init__(self, cfg: dict, url: str = "ws://127.0.0.1:7880"):
        self.cfg = cfg
        self.url = cfg.get("url", url)
        self.pins = [str(p).lstrip("D") for p in cfg.get("pins", [])]
        # circuits keys pins by bare number; report them the way the study named them ("D9")
        self.pin_names = {str(p).lstrip("D"): str(p) for p in cfg.get("pins", [])}
        self.ws = None
        self._id = 0
        self.last: dict[str, dict] = {}

    async def call(self, method: str, **params):
        self._id += 1
        await self.ws.send(json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == self._id:
                if "error" in msg:
                    e = msg["error"]
                    raise RunError(f"anvil-circuits {method}: {e.get('message')}", (e.get("data") or {}).get("kind", "runtime"))
                return msg.get("result")

    async def start(self):
        from websockets.asyncio.client import connect
        try:
            self.ws = await connect(self.url, max_size=64 * 2 ** 20)
        except OSError as e:
            raise RunError(f"anvil-circuits is not reachable at {self.url}: {e}", "runtime") from e
        await self.call("circuits.hello", client="anvil-motion")
        if self.cfg.get("project"):
            await self.call("project.open", path=self.cfg["project"])
        args = {"paused": True}
        if self.cfg.get("firmware"):
            args["firmware_name"] = self.cfg["firmware"]
        if self.cfg.get("wiring"):
            args["wiring"] = self.cfg["wiring"]
        await self.call("sim.start", **args)

    async def step(self, dt: float, inputs: list[dict]):
        r = await self.call("sim.step", seconds=dt, pins=self.pins, **({"inputs": inputs} if inputs else {}), **self.extra())
        self.last = r.get("pins", {})
        self._collect(r)
        return r

    # One-way coupling (nothing flows from motion into the firmware): fetch CHUNK seconds of
    # per-step pin summaries per call (circuits' sim.step `sub`), and request the next chunk
    # before consuming this one, so the emulator runs while motion steps. Step k still sees
    # exactly the summary of the sub-interval before it, as in 1 ms lockstep: bit-identical.
    CHUNK = 0.02

    def start_chunk(self, dt: float) -> None:
        n = max(1, int(round(self.CHUNK / dt)))
        self._pending = asyncio.create_task(self.call("sim.step", seconds=n * dt, sub=dt, pins=self.pins, **self.extra()))
        self._buf = getattr(self, "_buf", [])

    async def advance_chunked(self, dt: float) -> None:
        if not self._buf:
            r = await self._pending
            self._collect(r)
            self._buf = [s_.get("pins", {}) for s_ in r.get("steps", [])]
            if not self._buf:
                raise RunError("anvil-circuits sim.step returned no sub-steps; it needs `sub` (circuits 0ca4e31+)", "runtime")
            self.start_chunk(dt)
            await asyncio.sleep(0)  # let the request go out now, so emulation overlaps our physics
        self.last = self._buf.pop(0)

    async def drain(self) -> None:
        p = getattr(self, "_pending", None)
        if p is not None and not p.done():
            try:
                await p
            except Exception:
                pass

    def _collect(self, r: dict) -> None:
        """Firmware outputs to relay to the app (CONTRACT 55). circuits 9dad81b returns
        display {serial (new text), leds, servos, displays (only when changed), heaters?} with every
        sim.step, plus lines/vars when a trace or watch was asked for."""
        out = getattr(self, "_out", None)
        if out is None:
            out = self._out = {"serial": ""}
        disp = r.get("display") or {}
        if disp.get("serial"):
            out["serial"] += disp["serial"]
        for k in ("leds", "servos", "heaters"):
            if disp.get(k) is not None:
                out[k] = disp[k]
        if disp.get("displays"):
            out.setdefault("displays", {}).update(disp["displays"])
        if r.get("lines"):
            acc = out.setdefault("lines", {})
            for ln in r["lines"]:
                key = (ln.get("file"), ln.get("line"))
                acc[key] = acc.get(key, 0) + int(ln.get("hits", 0))
        if r.get("vars"):
            out["vars"] = r["vars"]
        if r.get("pins"):
            name = lambda p: self.pin_names.get(p, p if not p.isdigit() else f"D{p}")  # noqa: E731
            out["pins"] = {name(p): v.get("level") for p, v in r["pins"].items()}
            # the level is sampled at the end of the exchange: a servo pulse is high ~1.5 ms in 20,
            # so it reads "low" almost always; the duty over the exchange is what moves
            out["duty"] = {name(p): v.get("duty") for p, v in r["pins"].items() if v.get("duty") is not None}

    def take_outputs(self) -> dict:
        out = getattr(self, "_out", None) or {"serial": ""}
        self._out = {"serial": ""}
        if "lines" in out:  # (file, line) -> hits, as a JSON list
            out["lines"] = [{"file": f, "line": ln, "hits": h} for (f, ln), h in sorted(out["lines"].items(), key=lambda x: (str(x[0][0]), x[0][1] or 0))]
        return out

    def extra(self) -> dict:
        """trace/watch from the study's couple block, passed to every sim.step."""
        x = {}
        if self.cfg.get("trace"):
            x["trace"] = self.cfg["trace"] if isinstance(self.cfg["trace"], dict) else {"every": 64, "files": "sketch"}
        if self.cfg.get("watch"):
            x["watch"] = list(self.cfg["watch"])
        return x

    def value(self, pin: str, attr: str) -> float:
        p = self.last.get(str(pin).lstrip("D"), {})
        if attr == "pulse":
            v = p.get("last_pulse_us")
            return 0.0 if v is None else float(v) * 1e-6
        return float(p.get(attr) or 0.0)

    async def stop(self):
        if self.ws is not None:
            try:
                await self.call("sim.stop")
            except Exception:
                pass
            await self.ws.close()


# ------------------------------------------------------------------ the run

@dataclass
class RunOptions:
    realtime: bool = True
    frame_hz: float = 30.0
    record_every: int = 1  # physics steps per recorded sample
    dt: float | None = None  # overrides the study's (time_convergence reruns)
    t_end: float | None = None
    exchange: float | None = None  # overrides couple.exchange (exchange_convergence reruns)
    dt_scale: float = 1.0  # time_convergence reruns: every segment's step times this
    checks: bool = True  # False inside a check's own rerun
    convergence: bool = True  # False: skip time/exchange_convergence (an "inherited" sweep point)
    interactive: bool = False  # live inputs: realtime, two-way exchange, 60 Hz frames
    # Extra wearer series a client wants in every motion.frame (names or fnmatch patterns, e.g.
    # "wearer.moment:*"). Without it frames carry wearer.clip_t and the support forces only: 37 moments at 60 Hz
    # in every frame would be most of the frame for a plot nobody opened. The run result always has them all.
    stream: list | None = None
    replay: list | None = None  # an input timeline to re-apply at the same steps


@dataclass
class Run:
    run_id: str
    built: Built
    study: Compiled | None
    seats: list[dict]
    surfaces: list[dict]
    opts: RunOptions
    notify: Notify | None = None
    params: dict = field(default_factory=dict)
    faces: dict | None = None  # instance -> part-frame faces, for the seat_kept check
    input_log: list = field(default_factory=list)
    _pending: list = field(default_factory=list)
    _link_two_way: bool = False

    def submit_inputs(self, entries: list[dict]) -> dict:
        """Several inputs applied together at one exchange (a joystick's x and y, a gamepad poll):
        validated first, then queued as one group, so none lands without the others."""
        staged = []
        saved, self._pending = self._pending, []
        try:
            for e in entries:
                self.submit_input(e)
            staged = self._pending
        finally:
            self._pending = saved
        group = {"kind": "group", "items": staged}
        self._pending.append(group)
        return {"queued": True, "count": len(staged),
                "clamped": [i.get("name") for i in staged if i.get("clamped")]}

    def _accepts_board(self) -> bool:
        # an interactive coupled run accepts board inputs from the start, even before its circuits link
        # is up (they queue for the first exchange)
        return self._link_two_way or bool(self.opts.interactive and self.study and self.study.couple)

    def submit_input(self, entry: dict) -> dict:
        """A live input (CONTRACT 55): a study control applies from the next physics step, a board
        input at the start of the next exchange. Both are recorded with the step they took effect."""
        c = self.study
        if "serial" in entry:
            if not self._accepts_board():
                raise RunError("serial input needs a firmware-coupled run started with interactive: true", "validation")
            self._pending.append({"kind": "board", "serial": str(entry["serial"])})
            return {"queued": True, "applies": "at the start of the next exchange"}
        if "part" in entry:
            if not self._accepts_board():
                raise RunError("board inputs need a firmware-coupled run started with interactive: true "
                               "(a one-way run prefetches 20 ms and would miss the 5 ms bar)", "validation")
            self._pending.append({"kind": "board", "part": entry["part"], "control": entry["control"],
                                  "value": entry["value"]})
            return {"queued": True, "applies": "at the start of the next exchange"}
        name = entry.get("control")
        if not c or name not in c.controls:
            raise RunError(f"no study control {name!r}; declared: {', '.join(sorted(c.controls)) if c else 'none'}",
                           "validation")
        decl = c.controls[name]
        unit = decl.get("unit", "")
        from anvil_lang import units as _U
        try:
            v = float(_U.quantity(f"{entry['value']} {unit}" if unit and not isinstance(entry["value"], str)
                                  else entry["value"]).to_base_units().magnitude)
        except Exception as e:
            raise RunError(f"control {name}: cannot read {entry['value']!r} in {unit or 'units of 1'}: {e}", "validation") from e
        lo, hi = decl["range_si"]
        clamped = (lo is not None and v < lo) or (hi is not None and v > hi)
        if lo is not None:
            v = max(lo, v)
        if hi is not None:
            v = min(hi, v)
        self._pending.append({"kind": "control", "name": name, "value_si": v, "value": entry["value"], "clamped": clamped})
        return {"queued": True, "clamped": clamped, "applies": "from the next physics step"}
    state: str = "new"
    _pause: asyncio.Event = field(default_factory=asyncio.Event)
    _stop: bool = False

    def __post_init__(self):
        self._pause.set()

    def pause(self):
        self._pause.clear()
        self.state = "paused"

    def step_once(self, exchanges: int = 1) -> int:
        """While paused: advance `exchanges` exchange intervals (the coupling's exchange, or 5 ms of
        physics when nothing is coupled), emit the frame where it stops, and pause again."""
        n = max(1, int(exchanges)) * getattr(self, "_steps_per_ex", 1)
        self._step_until = getattr(self, "_step", 0) + n
        self._pause.set()
        return n

    def current_poses(self) -> dict:
        """Every body's pose now, on a paused run (run.heatmap): {instance: [pos, quat]}."""
        if self.state != "paused":
            raise RunError("the run is computing: pause it, or wait for it to finish", "validation")
        m, d = self._md
        return {"t": float(d.time),
                "poses": {k: [d.xpos[bid].tolist(), d.xquat[bid].tolist()] for k, bid in self.built.body_of.items()}}

    def drag_paused(self, args: dict) -> dict:
        """A pull while paused (CR-motion-4 5.1, grab-a-joint), on this run's own state. A wearer segment moves
        only the body's joints (its root and the suit stay); an instance moves only the suit. The body keeps
        the pulled pose while paused, and after resume a clip takes it back over 0.5 s."""
        if self.state != "paused":
            raise RunError("pull only while the run is paused (run.pause first)", "validation")
        m, d = self._md
        b = self.built
        inst = args["instance"]
        if inst not in b.body_of:
            raise RunError(f"no instance or body segment {inst!r}", "validation")
        if getattr(self, "_dragger", None) is None:
            from .drag import Dragger
            self._dragger = Dragger(b)
        dr = self._dragger
        wb = {bid for k, bid in b.body_of.items() if k.startswith("wearer.")}
        root_dofs = {int(m.jnt_dofadr[j]) for j in range(m.njnt)
                     if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "").startswith("wearer.root")}
        on_body = inst.startswith("wearer.")
        frozen = [k for k in range(m.nv) if (int(m.dof_bodyid[k]) in wb) != on_body or k in root_dofs]
        dr.set_qpos(d.qpos)
        r = dr.drag(inst, args["target_pose"], grab=args.get("grab"), frozen=frozen)
        d.qpos[:] = dr.d.qpos
        moved = [k for k in range(m.nv) if k not in set(frozen)]
        d.qvel[moved] = 0.0
        mujoco.mj_forward(m, d)
        if on_body and self._wdrv is not None:
            self._wdrv.grabbed()
        if on_body:
            r["joint_angles"] = {jid: float(d.qpos[m.jnt_qposadr[jm.mj_joints[0]]]) for jid, jm in b.joints.items()
                                 if jid.startswith("wearer.") and jm.mj_joints}
        r["t_sim"] = float(d.time)
        return r

    def resume(self):
        if getattr(self, "_wdrv", None) is not None:
            self._wdrv.resumed()
        self._pause.set()
        self.state = "running"

    def stop(self, reason: str | None = None):
        self._stop = True
        self._stop_reason = reason
        self._pause.set()

    async def _check_progress(self, op: str, t_end: float):
        """A notify for a check's rerun (time_convergence, exchange_convergence): it forwards the rerun's
        frames as motion.progress {op, run_id: THIS run, phase: "progress", progress, t_sim}, at most once a
        second. Without it a run went silent for the whole check (about twice the main run's time at
        dt/2), and a client waiting on frames, as anvil's motion_run does since eba9b8a, saw a stall."""
        if not self.notify:
            return None
        await self.notify("motion.progress", {"op": op, "run_id": self.run_id, "phase": "start",
                                              "message": f"checking {op.replace('_', ' ')}: a rerun"})
        last = [0.0]

        async def fwd(method: str, params: dict) -> None:
            if method != "motion.frame":
                return
            now = time.perf_counter()
            if now - last[0] < 1.0:
                return
            last[0] = now
            ts = float(params.get("t_sim", 0.0))
            await self.notify("motion.progress", {"op": op, "run_id": self.run_id, "phase": "progress",
                                                  "t_sim": ts, "progress": min(1.0, ts / t_end) if t_end else None})
        return fwd

    async def _check_done(self, op: str) -> None:
        if self.notify:
            await self.notify("motion.progress", {"op": op, "run_id": self.run_id, "phase": "done"})

    async def execute(self) -> dict:
        b = self.built
        m = b.model
        c = self.study
        # The physics step per time segment (CONTRACT 35: one segment unless the study gives several).
        if self.opts.dt or not (c and c.grid):
            dt0 = self.opts.dt or (c.dt if c else 1e-3)
            t_end = self.opts.t_end or (c.t_end if c else 5.0)
            dts = [dt0] * int(round(t_end / dt0))
        else:
            dts, t0g = [], 0.0
            for t_e, dt_k in c.grid:
                dt_k *= self.opts.dt_scale
                dts += [dt_k] * int(round((t_e - t0g) / dt_k))
                t0g = t_e
            t_end = self.opts.t_end or c.grid[-1][0]
            if self.opts.t_end:
                acc, cut = 0.0, len(dts)
                for i, x in enumerate(dts):
                    acc += x
                    if acc >= t_end - 1e-12:
                        cut = i + 1
                        break
                dts = dts[:cut]
        if c and c.couple and len(set(dts)) > 1:
            raise RunError("a firmware-coupled study takes one uniform step (circuits exchanges at a fixed step); "
                           "use a single time segment", "validation")
        dt = dts[0]
        m.opt.timestep = dt
        # Contact, limit and loop stiffness were set for the build's step; keep them at least 2x the
        # largest step this run will take, or a coarse segment goes unstable.
        stiff = 2 * max(dts)
        m.geom_solref[:, 0] = np.maximum(m.geom_solref[:, 0], stiff)
        m.jnt_solref[:, 0] = np.maximum(m.jnt_solref[:, 0], stiff)
        if m.neq:
            m.eq_solref[:, 0] = np.maximum(m.eq_solref[:, 0], stiff)
        m.opt.enableflags |= mujoco.mjtEnableBit.mjENBL_ENERGY
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        sio = {x["id"]: SeatIO(b, x) for s in self.seats for x in [s] + list(s.get("aliases") or []) if not x.get("held")}
        notes: list[str] = (list(c.warnings) + list(c.time_notes)) if c else []

        # Default friction (Bogdan: "friction applies like normal"): Coulomb at every seat a
        # study does not brake itself, mu from the seat's surface conditions.
        own = {(a.on, (a.to or {}).get("dof")) for a in (c.applies if c else []) if a.kind in ("friction", "prescribe")}
        from .context import pose_at
        ctx_moving = [(cid, keys) for cid, keys in (getattr(b, "context", None) or {}).items() if len(keys) > 1]
        # Prescribed freedoms: switch on the joint's drive constraint (model.py adds one, off, per freedom)
        drives = {}  # apply index -> (eq id, qpos adr, sign, slot)
        for ai, a in enumerate(c.applies if c else []):
            if a.kind != "prescribe":
                continue
            io_ = sio[a.on]
            if io_.loop:
                raise RunError(f"{a.label}: seat {a.on} closes a loop; a prescribed motion needs a tree joint", "validation")
            slot = io_.rot if a.to["dof"] == "rot" else io_.trans
            if slot is None:
                raise RunError(f"{a.label}: seat {a.on} has no {a.to['dof']} freedom", "validation")
            jid = next(j for j in range(m.njnt) if int(m.jnt_qposadr[j]) == slot[0])
            eid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)}__drive")
            if eid < 0:
                raise RunError(f"{a.label}: seat {a.on} has no drive constraint in this model", "internal")
            d.eq_active[eid] = 1
            # Explicit stiffness k and damping b (MuJoCo's negative solref form), impedance ~1: the constraint
            # then delivers its reference acceleration a_ref = -b*v - k*(q - target), and each step the target
            # is set so a_ref lands the joint exactly on the next step's prescribed position (below).
            tc = 2 * float(m.opt.timestep)
            m.eq_solref[eid] = [-1.0 / tc ** 2, -2.0 / tc]
            m.eq_solimp[eid] = [0.9999, 0.9999, 0.001, 0.5, 2.0]
            drives[ai] = (eid, slot[2], slot[0], slot[1])
        # The wearer's clip (CR-motion-4 M2): the body follows recorded motion; its drives' forces are recorded.
        wdrv = None
        if getattr(b, "wearer", None) is not None:
            from .wearer_drive import WearerDriver
            try:
                wdrv = WearerDriver(b, m, d, (b.wearer_cfg or {}).get("motion") or {}, dt)
            except (FileNotFoundError, KeyError, ValueError) as e:
                raise RunError(f"wearer motion: {e}", "validation") from e
            if wdrv.clip is not None:
                notes.append(f"wearer: {b.wearer.profile.id} plays {wdrv.clip.id} ({wdrv.clip.meta['licence']}), "
                             f"speed {wdrv.speed_cfg}, {'looping' if wdrv.loop else 'once'}; the body is kinematic: "
                             "its joints follow the clip exactly and their drive torques are the effort it takes")
            else:
                notes.append(f"wearer: {b.wearer.profile.id} holds its pose (no clip); a pull while paused moves it")
        self._wdrv = wdrv
        if wdrv is not None and wdrv.suit is not None:
            notes.extend(wdrv.suit.notes)
        w_stream: set = set()
        if wdrv is not None:
            import fnmatch
            pats = ["wearer.clip_t", "wearer.support_force", "wearer.support_force_z"] + list(self.opts.stream or [])
            w_stream = {n for n in wdrv.names if any(fnmatch.fnmatchcase(n, p) for p in pats)}
        self._md = (m, d)
        w_rec: list = []
        # With a wearer playing a clip, the body's energy comes from the clip (it is driven kinematically), so
        # energy_balance covers the rest: the suit's own freedoms and bodies, with the work done on them by
        # everything, contact with the body included. The mass matrix is block-diagonal between the two trees.
        dmask = bmask = None
        if wdrv is not None:
            wbodies = {bid for k, bid in b.body_of.items() if k.startswith("wearer.")}
            dmask = np.array([int(m.dof_bodyid[k]) not in wbodies for k in range(m.nv)], bool)
            bmask = np.array([k != 0 and k not in wbodies for k in range(m.nbody)], bool)
            notes.append("energy_balance covers the suit's own freedoms (contact with the body included), not the "
                         "body: the body is driven by its clip, which supplies its energy")

        def energies() -> tuple[float, float]:
            if dmask is None:
                mujoco.mj_energyPos(m, d)
                mujoco.mj_energyVel(m, d)
                return float(d.energy[0]), float(d.energy[1])
            mv = np.zeros(m.nv)
            mujoco.mj_mulM(m, d, mv, d.qvel)
            ke = 0.5 * float(d.qvel[dmask] @ mv[dmask])
            pe = float(-(m.body_mass[bmask] * (d.xipos[bmask] @ m.opt.gravity)).sum())
            return pe, ke
        default_fr = []
        for s in self.seats:
            if s.get("held"):
                continue
            mu, src = _seat_mu(s, self.surfaces)
            dofs = {"hinge": ["rot"], "cylindrical": ["rot", "trans"], "slider": ["trans"], "ball": ["rot"]}.get(s["kind"], [])
            for dof in dofs:
                if (s["id"], dof) in own:
                    continue
                if mu is None:
                    note = f"seat {s['id']}: no surface or material friction data; frictionless"
                    if note not in notes:  # once per seat, not per freedom
                        notes.append(note)
                    continue
                if sio[s["id"]].loop:
                    notes.append(f"seat {s['id']}: closes a loop; default friction is not applied there yet")
                    continue
                r = s.get("radius") or 0.0
                default_fr.append((sio[s["id"]], dof, mu * (r if dof == "rot" else 1.0)))
                notes.append(f"seat {s['id']} ({dof}): Coulomb friction mu = {mu} ({src}), torque/force = mu"
                             f"{'*r' if dof == 'rot' else ''}*reaction")
        need_rne = bool(default_fr) or any(i.fn == "reaction" for i in (c.inputs if c else []))

        reactors: dict[str, ReactorBlock] = {}
        link: CircuitsLink | None = None
        one_way = False
        n_ex = 1
        ex_buf: list = []
        if c and c.couple:
            if c.couple.get("service", "anvil-circuits") != "anvil-circuits":
                raise RunError(f"couple.service {c.couple.get('service')!r}: only anvil-circuits", "validation")
            link = CircuitsLink(c.couple)
            await link.start()
            # board inputs (live, or replayed from a recorded run) need the two-way path: one-way never sends any
            replays_board = any(e.get("kind") == "board" for e in (self.opts.replay or []))
            one_way = not any(a.kind == "input" for a in c.applies) and not self.opts.interactive and not replays_board
            if one_way:
                link.start_chunk(c.dt if not self.opts.dt else self.opts.dt)
                notes.append(f"firmware coupling: one-way (no inputs to the firmware), {link.CHUNK * 1e3:.0f} ms chunks "
                             "of 1-step pin summaries, pipelined; identical to lockstep")
            else:
                from anvil_lang import units as _U
                ex = self.opts.exchange or float(_U.quantity(c.couple.get("exchange", "5 ms")).to("s").magnitude)
                n_ex = max(1, int(round(ex / (self.opts.dt or c.dt))))
                ex = n_ex * (self.opts.dt or c.dt)
                notes.append(f"firmware coupling: two-way; sensor inputs to the firmware are sampled every {ex * 1e3:g} ms "
                             f"(sample-and-hold), pin outputs come back every step" +
                             ("" if n_ex > 1 else " (lockstep)"))
        y = list(c.y0) if c else []
        u = [0.0] * (len(c.inputs) if c else 0)
        ctrl = {n: d["default_si"] for n, d in (c.controls if c else {}).items()}
        board_due: list[dict] = []  # board inputs waiting for the next exchange
        applied_since_frame: list[dict] = []
        replay = sorted(self.opts.replay or [], key=lambda e: e["t_sim"])
        self._link_two_way = bool(link and not one_way)
        if self.opts.interactive:
            self.opts.frame_hz = max(self.opts.frame_hz, 60.0)
        na = len(c.alg_names) if c else 0
        ny = len(c.y_names) if c else 0

        def read_inputs():
            if need_rne:
                mujoco.mj_rnePostConstraint(m, d)
            for k, inp in enumerate(c.inputs if c else []):
                if inp.kind == "seat":
                    u[k] = sio[inp.args[0]].value(d, inp.fn)
                elif inp.kind == "point":
                    inst, loc = inp.args
                    p, bid = _point(d, b, inst, loc)
                    ax = "xyz".index(inp.fn[-1])
                    u[k] = p[ax] if inp.fn.startswith("pos") else _point_vel(m, d, bid, p)[ax]
                elif inp.kind == "pair":
                    (ia, la), (ib, lb) = inp.args
                    pa, ba = _point(d, b, ia, la)
                    pb, bb = _point(d, b, ib, lb)
                    L = float(np.linalg.norm(pb - pa))
                    if inp.fn == "length":
                        u[k] = L
                    else:
                        rel = _point_vel(m, d, bb, pb) - _point_vel(m, d, ba, pa)
                        u[k] = float(np.dot(rel, (pb - pa) / L)) if L > 0 else 0.0
                elif inp.kind == "pin":
                    u[k] = link.value(inp.args[0], inp.fn) if link else 0.0
                elif inp.kind == "reactor":
                    r = reactors.get(inp.args[0])
                    u[k] = r.state()[inp.fn] if r else 0.0
                elif inp.kind == "control":
                    u[k] = ctrl[inp.args[0]]
                elif inp.kind == "table":
                    u[k] = _table_at(c.tables[inp.args[0]], d.time)

        # Reactors start from their volume expression at t = 0.
        if c:
            for spec in c.reactors:
                reactors[spec["id"]] = ReactorBlock(spec, self.params)
            if reactors:
                read_inputs()
                outs = c.fn(0.0, y, u)
                for a in c.applies:
                    if a.kind == "reactor_volume":
                        reactors[a.on].start(float(outs[na + ny + a.out]))
                        notes.append(f"reactor {a.on}: Cantera {reactors[a.on].cite['mechanism']}")

        names = (c.alg_names + c.y_names + [i.name for i in c.inputs] +
                 [f"__apply{a.out}" for a in c.applies if a.kind in ("torque", "force", "force_between")]) if c else []
        # Storage (exo-trial: a 396k-step run's per-step Python lists reached ~1 GB and the OOM killer
        # took the whole service): preallocated arrays, values at every step (checks and requirements
        # must see every peak), poses for playback thinned to STORE_MAX samples.
        nvals = (len(c.alg_names) + len(c.y_names) + len(c.inputs) +
                 sum(1 for a in c.applies if a.kind in ("torque", "force", "force_between")) +
                 2 * sum(1 for a in c.applies if a.kind == "prescribe")) if c else 0
        need = len(dts) * (nvals + 1) * 8
        if need > VALUES_BUDGET:
            raise RunError(f"this run would hold {need / 2 ** 20:.0f} MB of series ({len(dts)} steps x {nvals} values), over "
                           f"its {VALUES_BUDGET / 2 ** 20:.0f} MB budget: use a larger dt, a shorter end, or fewer quantities",
                           "validation")
        pose_every = max(1, -(-len(dts) // STORE_MAX))
        rec_tv = np.empty(len(dts), np.float64)
        rec_vals = np.empty((len(dts), nvals), np.float64)
        npose = -(-len(dts) // pose_every)
        rec_pt = np.empty(npose, np.float32)
        rec_pose = np.empty((npose, 7 * len(b.body_of)), np.float32)
        nrec = 0
        npr = 0
        insts = list(b.body_of)
        bids = [b.body_of[i] for i in insts]
        E0 = None
        e_lo, e_hi, ke_hi = math.inf, -math.inf, 0.0
        W_app = W_con = W_pas = 0.0
        # loop closures only: the drive constraints of prescribed seats are equalities too, and their
        # tracking error (rad or m) was once reported as a 10 mm loop gap
        loop_eqs = np.array(sorted({e for jm in b.joints.values() for e in jm.eq}), dtype=int)
        has_eq = len(loop_eqs) > 0
        loop_gap = 0.0
        pen = 0.0
        pen_where = ""
        sustained = 0.0
        from collections import deque
        pen_win: deque = deque(maxlen=max(1, int(round(0.02 / dt))))
        at_limit_steps: dict[tuple, list] = {}  # (seat, freedom, end) -> [steps, first t, value]
        # third-part stops (anvil-ba, trial2): a seat's MOVING part touching a part other than its seat
        # partner, e.g. an arm swinging into a post. (moving, other, seat) -> [first t, seat value then, steps]
        mover_seats = {s_["moving"]: s_ for s_ in self.seats if s_.get("moving") and not s_.get("held")
                       and s_["kind"] in ("hinge", "cylindrical", "slider")}
        inst_of_body = {bid: i for i, bid in b.body_of.items()}
        touches: dict[tuple, list] = {}
        limited = [j for j in range(m.njnt) if m.jnt_limited[j]]
        seat_of_j = {j: sid for sid, jm in b.joints.items() for j in jm.mj_joints}
        # seat_kept: the seats recognised at the start must still be recognisable from the
        # poses during the run. It caught nothing until a pin fell out of its bore while every
        # other check passed (a wrong limit); it is the guard for that whole class of bug.
        seat_pairs = {(s_["a"], s_["b"]): s_["id"] for s_ in self.seats if s_["kind"] != "fixed" and not s_.get("held")}
        lost: dict[str, float] = {}
        kept_every = max(1, int(round(0.1 / dt))) if (self.faces and seat_pairs) else 0
        frame_no = 0
        win = [time.perf_counter(), 0.0]
        mode_now = ["live"]
        last_frame_wall = 0.0
        last_poses = None
        wall0 = time.perf_counter()
        busy = 0.0
        nsteps = len(dts)
        self._steps_per_ex = max(1, n_ex if (link and not one_way) else int(round(0.005 / dt)))
        self.state = "running"
        status = "ok"
        err = None
        try:
            for step in range(nsteps):
                if dts[step] != dt:
                    dt = dts[step]
                    m.opt.timestep = dt
                if self._stop:
                    status = "interrupted" if getattr(self, "_stop_reason", None) else "stopped"
                    if getattr(self, "_stop_reason", None):
                        notes.append(f"{self._stop_reason} at t = {d.time:.4f} s of {t_end:g} s; the run up to there is kept")
                    break
                self.t_sim, self.t_end_run = d.time, t_end
                self._step = step
                if getattr(self, "_step_until", None) is not None and step >= self._step_until:
                    self._step_until = None
                    self._pause.clear()
                    self.state = "paused"
                    if self.notify:
                        await self.notify("motion.frame", {"run_id": self.run_id, "frame": frame_no + 1, "t_sim": d.time,
                                                           "stepped": True, "progress": min(1.0, d.time / t_end),
                                                           "poses": {i: {"pos": d.xpos[bid].tolist(), "quat": d.xquat[bid].tolist()}
                                                                     for i, bid in zip(insts, bids)},
                                                           **({"firmware": link.take_outputs()} if link else {})})
                        frame_no += 1
                if not self._pause.is_set():
                    pw = time.perf_counter()
                    await self._pause.wait()
                    wall0 += time.perf_counter() - pw  # paused time does not count against real time
                tb = time.perf_counter()
                t = d.time
                due = list(self._pending)
                self._pending.clear()
                # Replay by simulated time, so it still works after the firmware, the geometry or dt
                # changed ("did my fix work for the same presses?"); with nothing changed it is the
                # same step, so the run is reproduced exactly.
                while replay and replay[0]["t_sim"] <= t + 1e-12:
                    due.append(replay.pop(0))
                flat = []
                for e in due:
                    flat.extend(e["items"] if e.get("kind") == "group" else [e])
                for e in flat:
                    if e["kind"] == "control":
                        ctrl[e["name"]] = e["value_si"]
                        rec = {"t_sim": t, "step": step, "kind": "control", "name": e["name"],
                               "value_si": e["value_si"], "value": e.get("value")}
                        self.input_log.append(rec)
                        applied_since_frame.append(rec)
                    else:
                        board_due.append(e)
                read_inputs()
                d.qfrc_applied[:] = 0
                vals = []
                pin_inputs = []
                if c:
                    outs = c.fn(t, y, u)
                    for a in c.applies:
                        v = float(outs[na + ny + a.out])
                        if not math.isfinite(v):
                            raise RunError(f"{a.label} became {v} at t = {t:.4f} s", "solver")
                        if a.kind == "torque":
                            sio[a.on].torque(d, v)
                        elif a.kind == "force":
                            sio[a.on].force(d, v)
                        elif a.kind == "force_between":
                            (ia, la), (ib, lb) = a.between
                            pa, ba_ = _point(d, b, ia, la)
                            pb, bb_ = _point(d, b, ib, lb)
                            L = np.linalg.norm(pb - pa)
                            if L > 1e-9:
                                n_ = (pb - pa) / L
                                mujoco.mj_applyFT(m, d, v * n_, np.zeros(3), pa, ba_, d.qfrc_applied)
                                mujoco.mj_applyFT(m, d, -v * n_, np.zeros(3), pb, bb_, d.qfrc_applied)
                        elif a.kind == "friction":
                            if not sio[a.on].friction(v, (a.to or {}).get("dof", "rot")) and step == 0:
                                notes.append(f"{a.label}: seat {a.on} closes a loop; friction is not applied there yet")
                        elif a.kind == "input":
                            pin_inputs.append({**a.to, "value": v})
                    if drives:
                        # the prescribed position at the END of this step (the expression at t + dt)
                        # table() is an input read at the step's time: read it again at t + dt for this
                        # (reusing this step's u left the joint one step behind its path)
                        u_next = u.copy()
                        for k_in, inp in enumerate(c.inputs):
                            if inp.kind == "table":
                                u_next[k_in] = _table_at(c.tables[inp.args[0]], t + dt)
                        outs_next = c.fn(t + dt, y, u_next)
                        for ai, (eid, sg, qa, va) in drives.items():
                            q_next = float(outs_next[na + ny + c.applies[ai].out]) * sg  # seat value = sg * qpos
                            q_n, v_n = float(d.qpos[qa]), float(d.qvel[va])
                            # semi-implicit Euler: q_next = q_n + dt*(v_n + dt*a), so the acceleration that lands on it:
                            a_des = (q_next - q_n) / dt ** 2 - v_n / dt
                            k_, b_ = -float(m.eq_solref[eid, 0]), -float(m.eq_solref[eid, 1])
                            m.eq_data[eid, 0] = q_n + (a_des + b_ * v_n) / k_  # a_ref = -b v - k (q - target) = a_des
                    vals = list(outs[:na]) + list(y) + list(u)
                    drive_slots = []
                    for ai, a in enumerate(c.applies):
                        if a.kind in ("torque", "force", "force_between"):
                            vals.append(float(outs[na + ny + a.out]))
                        elif a.kind == "prescribe":
                            vals.append(float(outs[na + ny + a.out]))
                            drive_slots.append((len(vals), ai))
                            vals.append(0.0)  # the drive, filled in after the step
                for sx, dof, k in default_fr:
                    sx.friction(k * sx.reaction(d), dof)
                # energy bookkeeping uses the velocities at the start of the step
                if E0 is None:
                    E0 = sum(energies())
                for cid, keys in ctx_moving:
                    p_, q_ = pose_at(keys, d.time)
                    d.mocap_pos[m.body_mocapid[b.body_of[cid]]] = p_
                    d.mocap_quat[m.body_mocapid[b.body_of[cid]]] = q_
                if wdrv is not None:
                    wdrv.before_step(ctrl)
                v_old = d.qvel.copy()
                mujoco.mj_step(m, d)
                w_now = wdrv.after_step() if wdrv is not None else None
                v_mid = 0.5 * (v_old + d.qvel)  # trapezoid over the step
                if drives:
                    ne = d.nefc
                    for pos_, ai in drive_slots:
                        eid, sg = drives[ai][0], drives[ai][1]
                        rows = np.nonzero((d.efc_type[:ne] == _EQ) & (d.efc_id[:ne] == eid))[0]
                        # the joint constraint's force along its own freedom, in the seat's sign
                        vals[pos_] = float(sg * d.efc_force[rows].sum()) if len(rows) else 0.0
                if step % 10 == 0:  # the energy exchanged sets the check's scale
                    pe_, ke_ = energies()
                    e_lo = min(e_lo, pe_); e_hi = max(e_hi, pe_)
                    ke_hi = max(ke_hi, ke_)
                if dmask is None:
                    W_app += float(d.qfrc_applied @ v_mid) * dt
                    W_con += float(d.qfrc_constraint @ v_mid) * dt
                    W_pas += float(d.qfrc_passive @ v_mid) * dt
                else:
                    W_app += float(d.qfrc_applied[dmask] @ v_mid[dmask]) * dt
                    W_con += float(d.qfrc_constraint[dmask] @ v_mid[dmask]) * dt
                    W_pas += float(d.qfrc_passive[dmask] @ v_mid[dmask]) * dt
                if c and ny:
                    y = rk4(c, t, y, u, dt)
                if reactors:
                    outs2 = c.fn(t, y, u)
                    vols = {a.on: float(outs2[na + ny + a.out]) for a in c.applies if a.kind == "reactor_volume"}
                    heat = {a.on: float(outs2[na + ny + a.out]) for a in c.applies if a.kind == "reactor_heat_loss"}
                    for rid, r in reactors.items():
                        r.step(vols[rid], heat.get(rid, 0.0), dt)
                if link:
                    if one_way:
                        await link.advance_chunked(dt)
                    else:
                        # Two-way: every n_ex steps send the inputs as they are now and get n_ex
                        # per-step summaries back; n_ex = 1 is exactly the old 1 ms lockstep.
                        if not ex_buf:
                            sent = pin_inputs + [({"serial": e["serial"]} if "serial" in e else
                                                  {"part": e["part"], "control": e["control"], "value": e["value"]})
                                                 for e in board_due]
                            for e in board_due:
                                rec = {"t_sim": d.time, "step": step + 1, "kind": "board",
                                       **({"serial": e["serial"]} if "serial" in e else
                                          {"part": e["part"], "control": e["control"], "value": e["value"]})}
                                self.input_log.append(rec)
                                applied_since_frame.append(rec)
                            board_due = []
                            r = await link.call("sim.step", seconds=n_ex * dt, sub=dt, pins=link.pins,
                                                **({"inputs": sent} if sent else {}), **link.extra())
                            link._collect(r)
                            ex_buf = [s_.get("pins", {}) for s_ in r.get("steps", [])] or [r.get("pins", {})]
                        link.last = ex_buf.pop(0)
                # monitors
                if has_eq and d.nefc:  # vectorised: a Python loop over every row cost ~1 s per 100k steps
                    ne = d.nefc
                    sel = (d.efc_type[:ne] == _EQ) & np.isin(d.efc_id[:ne], loop_eqs)
                    if sel.any():
                        loop_gap = max(loop_gap, float(np.abs(d.efc_pos[:ne][sel]).max()))
                pen_now = 0.0
                for k in range(d.ncon):
                    if -float(d.contact[k].dist) > pen_now:
                        pen_now = -float(d.contact[k].dist)
                        kk = k
                if pen_now > pen:
                    pen = pen_now
                    cg = d.contact[kk].geom
                    pen_where = (f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[cg[0]]))} / "
                                 f"{mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[cg[1]]))} at t = {d.time:.3f} s")
                # Sustained depth: the smallest depth over the last 20 ms. An impact spike (a ball travels
                # 6 mm per 1 ms step at 6 m/s before its first contact exists) does not count; sinking does.
                pen_win.append(pen_now)
                if len(pen_win) == pen_win.maxlen:
                    sustained = max(sustained, min(pen_win))
                for j in limited:
                    q = d.qpos[m.jnt_qposadr[j]]
                    lo, hi = m.jnt_range[j]
                    if q <= lo + 1e-4 or q >= hi - 1e-4:
                        sid = seat_of_j.get(j)
                        fr = "turn" if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else "slide"
                        sg = joint_sign(b, sid) if sid in b.joints else 1.0
                        val = float(sg * q)
                        # the end in the seat's own sign: "max" is the larger seat value
                        end = "max" if (q >= hi - 1e-4) == (sg > 0) else "min"
                        rec_ = at_limit_steps.setdefault((sid, fr, end), [0, float(d.time), val])
                        rec_[0] += 1
                if mover_seats and d.ncon:
                    for k in range(d.ncon):
                        con = d.contact[k]
                        if con.dist > 0:
                            continue
                        i1 = inst_of_body.get(int(m.geom_bodyid[con.geom1]))
                        i2 = inst_of_body.get(int(m.geom_bodyid[con.geom2]))
                        for mv, ot in ((i1, i2), (i2, i1)):
                            st_ = mover_seats.get(mv)
                            if st_ is None or ot is None or ot in (st_["a"], st_["b"]):
                                continue
                            key = (mv, ot, st_["id"])
                            tr = touches.get(key)
                            if tr is None:
                                fn = "pos" if st_["kind"] == "slider" else "angle"
                                io_ = sio.get(st_["id"])
                                touches[key] = [float(d.time), io_.value(d, fn) if io_ else None, 1, fn]
                            else:
                                tr[2] += 1
                if kept_every and step % kept_every == 0:
                    _seat_probe(d, b, self.faces, seat_pairs, lost, d.time)
                rec_tv[nrec] = t
                if nvals:
                    rec_vals[nrec] = vals
                if w_now is not None:
                    w_rec.append(w_now)
                nrec += 1
                if step % pose_every == 0:
                    rec_pt[npr] = t
                    rec_pose[npr] = np.concatenate([np.concatenate([d.xpos[i], d.xquat[i]]) for i in bids])
                    npr += 1
                busy += time.perf_counter() - tb
                # frames and pacing
                now = time.perf_counter()
                if self.notify and (now - last_frame_wall >= 1 / self.opts.frame_hz or step == nsteps - 1):
                    last_frame_wall = now
                    frame_no += 1
                    poses = {}
                    for i, bid in zip(insts, bids):
                        cur = np.concatenate([d.xpos[bid], d.xquat[bid]])
                        if last_poses is None or np.max(np.abs(cur - last_poses[i])) > 1e-7:
                            poses[i] = {"pos": cur[:3].tolist(), "quat": cur[3:].tolist()}
                    last_poses = {i: np.concatenate([d.xpos[bid], d.xquat[bid]]) for i, bid in zip(insts, bids)}
                    await self.notify("motion.frame", {"run_id": self.run_id, "frame": frame_no, "t_sim": d.time,
                                                       "progress": min(1.0, d.time / t_end),
                                                       "eta_s": (time.perf_counter() - wall0) * (t_end - d.time) / max(d.time, 1e-9),
                                                       "poses": poses,
                                                       **({"inputs_applied": applied_since_frame} if applied_since_frame else {}),
                                                       **({"firmware": link.take_outputs()} if link else {}),
                                                       "values": {**({s["name"]: v for s, v in zip(c.series(), vals)} if c else {}),
                                                                  **({n: v for n, v in zip(wdrv.names, w_now) if n in w_stream}
                                                                     if (wdrv is not None and w_now is not None) else {})}})
                    applied_since_frame = []
                # Keeping up is re-judged every 0.25 s: falling behind needs both a slow window (< 0.9x)
                # and more than 0.2 s of accumulated lag, so warm-up does not condemn a run that then
                # keeps up (anvil-19 saw "slow" at 0.8x on a demo that runs at 1.7x), while a 20 ms
                # chemistry run that takes 0.7 s is still caught; a run that recovers says "live".
                now_w = time.perf_counter()
                if self.opts.realtime and self.notify and now_w - win[0] >= 0.25:
                    rate = (d.time - win[1]) / (now_w - win[0])
                    win[0], win[1] = now_w, d.time
                    behind = (now_w - wall0) - d.time  # seconds of wall time the run has fallen behind
                    if rate >= 0.95 and behind < 0.2:
                        want = "live"
                    elif rate < 0.9 and behind > 0.2:
                        want = "slow" if self.opts.interactive else "computing"
                    else:
                        want = mode_now[0]
                    if want != mode_now[0]:
                        mode_now[0] = want
                        await self.notify("motion.mode", {"run_id": self.run_id, "mode": want, "rate": rate,
                                                          "eta_s": (t_end - d.time) / max(rate, 1e-9),
                                                          "detail": {"live": f"keeping up again ({rate:.2f}x)",
                                                                     "slow": f"running live at {rate:.2f}x real time: inputs still apply at "
                                                                             "the next exchange, in simulated time",
                                                                     "computing": f"computing at {rate:.2f}x real time; it will play "
                                                                                  "back at true speed when done"}[want]})
                if self.opts.realtime:
                    ahead = d.time - (time.perf_counter() - wall0)
                    if ahead > 0.005:
                        await asyncio.sleep(ahead)
                elif step % 200 == 0:
                    await asyncio.sleep(0)  # let the server breathe on long batch runs
        except RunError as e:
            status, err = "error", e
        finally:
            if link:
                await link.drain()
                await link.stop()
        wall = time.perf_counter() - wall0
        mujoco.mj_forward(m, d)  # positions after the last step, not before it
        if kept_every:
            _seat_probe(d, b, self.faces, seat_pairs, lost, d.time)
        E1 = sum(energies())
        dE = E1 - (E0 if E0 is not None else E1)  # E0 = 0.0 is a valid energy
        scale = max(abs(dE), abs(W_app), abs(W_con), abs(W_pas), ke_hi, (e_hi - e_lo) if e_hi > e_lo else 0.0, 1e-12)
        resid = dE - (W_app + W_con + W_pas)
        sim_t = d.time
        rtf_busy = sim_t / busy if busy > 0 else float("inf")
        checks = [
            {"name": "energy_balance",
             "status": ("info" if (wdrv is not None and wdrv.suit is not None and wdrv.suit.pins) else
                        "pass" if abs(resid) <= 0.01 * scale else "fail"),
             "detail": f"dE {dE:.6g} J vs work {W_app + W_con + W_pas:.6g} J (applied {W_app:.6g}, constraints and "
                       f"friction {W_con:.6g}, passive {W_pas:.6g}); residual {100 * abs(resid) / scale:.3f} % of the largest energy term"
                       + ("; not judged: a suit part is driven like the body (its pin follows the knee), and a driven "
                          "freedom's work is not resolved step by step" if (wdrv is not None and wdrv.suit is not None
                                                                             and wdrv.suit.pins) else "")},
            {"name": "loop_gap", "status": "pass" if loop_gap <= 1e-4 else "fail",
             "detail": f"largest closure gap {loop_gap * 1e3:.4f} mm (limit 0.1 mm)"},
            {"name": "penetration", "status": "pass" if sustained <= 5e-4 else "fail",
             "detail": f"deepest contact held for 20 ms: {sustained * 1e3:.4f} mm (limit 0.5 mm)"},
            {"name": "impact_penetration", "status": "info",
             "detail": f"peak contact depth {pen * 1e3:.3f} mm" + (f", {pen_where}" if pen_where else "") +
                       " (an impact transient of discrete contact detection at this time step)"},
            _free_parts_check(b, self.seats, rec_pose[:npr], insts, c.free if c else None),
            ({"name": "seat_kept", "status": "fail" if lost else "pass",
              "detail": ("; ".join(f"{sid} came apart by t = {tl:.3f} s" for sid, tl in lost.items())
                         if lost else f"all {len(seat_pairs)} seats still engaged (checked every 0.1 s and at the end)")}
             if kept_every else {"name": "seat_kept", "status": "fail" if (seat_pairs and not self.faces) else "info",
                                 "detail": ("seats exist but the run has no face data to check them: report this"
                                            if seat_pairs and not self.faces else "no moving seats to check")}),
            _stops_check(at_limit_steps, touches, dt, nrec * dt),
            # pass/fail only for a run meant to play live; a batch run, or one that switched to computing
            # ahead, was never meant to keep up, so a slow one is information, not a failure (F10).
            {"name": "realtime",
             "status": ("pass" if rtf_busy >= 1 else "fail") if (self.opts.realtime and mode_now[0] != "computing") else "info",
             "detail": f"computed at {rtf_busy:.2f}x real time ({1e6 * busy / max(1, nrec):.0f} us per step)"
                       + ("" if self.opts.realtime and mode_now[0] != "computing" else
                          "; computed ahead, then played back at true speed" if mode_now[0] == "computing" else "; a batch run")},
        ]
        if wdrv is not None and wdrv.suit is not None:
            checks.append(wdrv.suit.check())
        series = {}
        arr = rec_vals[:nrec]
        rec_t = rec_tv[:nrec]
        keep = max(1, -(-nrec // STORE_MAX))  # stored/returned series: at most STORE_MAX points
        series = {}
        if c:
            meta = c.series()
            t_list = rec_t[::keep].tolist()
            for k, s_ in enumerate(meta):
                series[s_["name"]] = {"unit": s_["unit"], "t": t_list, "v": arr[::keep, k].tolist() if arr.size else []}
        if wdrv is not None and wdrv.suit is not None and wdrv.suit.softened:
            notes.append("suit contact softened for stability (explicit penalty limit) on "
                         + ", ".join(f"{k} in {v} contact steps" for k, v in wdrv.suit.softened.items())
                         + ": the skin pressure there is a lower bound")
        if wdrv is not None and w_rec:
            W_ = np.asarray(w_rec)
            tw = rec_t[: len(W_)]
            for k, name in enumerate(wdrv.names):
                unit = wdrv.units.get(name, "")
                series[name] = {"unit": unit, "t": tw[::keep].tolist(), "v": W_[::keep, k].tolist()}
        drives = []
        if c and arr.size:
            names_all = [s_["name"] for s_ in c.series()]
            units_all = {s_["name"]: s_["unit"] for s_ in c.series()}
            for a in c.applies:
                if a.kind != "prescribe" or a.to["name"] not in names_all:
                    continue
                col = arr[:, names_all.index(a.to["name"])]
                kpk = int(np.argmax(np.abs(col)))
                dr = {"name": a.to["name"], "seat": a.on, "unit": units_all[a.to["name"]], "final": float(col[-1]),
                      "peak": float(col[kpk]), "peak_t": float(rec_t[kpk])}
                jumps = a.to.get("jumps") or []
                if jumps:
                    # peaks at a jump are the table's impulse; report the peak away from them (+-10 ms) too
                    near = np.zeros(len(rec_t), bool)
                    for tj in jumps:
                        near |= np.abs(rec_t - tj) <= 0.010
                    clean = np.where(near, 0.0, np.abs(col))
                    kc = int(np.argmax(clean))
                    dr.update({"jumps": jumps, "peak_away_from_jumps": float(col[kc]), "peak_away_t": float(rec_t[kc])})
                    notes.append(f"drive {a.to['name']}: peak {col[kpk]:.4g} {dr['unit']} at t = {rec_t[kpk]:.3f} s"
                                 f"{' (at a jump of its table: an artefact)' if near[kpk] else ''}; away from the table's "
                                 f"jumps at t = {', '.join(f'{x:g}' for x in jumps)} s the peak is {col[kc]:.4g} {dr['unit']} "
                                 f"at t = {rec_t[kc]:.3f} s")
                drives.append(dr)
        if keep > 1:
            notes.append(f"series stored every {keep} steps ({len(rec_t[::keep])} points of {nrec}); checks, requirements "
                         "and metrics used every step")
        # Convergence checks rerun the study; they never run inside their own reruns.
        if c and self.opts.checks and self.opts.convergence and status == "ok":
            keys = c.alg_names + c.y_names or [i.label for i in c.inputs]
            if "time_convergence" in c.checks:
                t0c = time.perf_counter()
                # The rerun replays this run's inputs at the same simulated times: without them, a button
                # pressed live would make the comparison measure the press, not the time step (anvil-19).
                fine = await Run(self.run_id + "-dt2", self.built, c, self.seats, self.surfaces,
                                 RunOptions(realtime=False, dt=None if (c.grid and len(c.grid) > 1) else dt / 2,
                                            dt_scale=0.5, t_end=t_end, checks=False,
                                            exchange=(n_ex * dt if link and not one_way else None),
                                            replay=list(self.input_log)),
                                 await self._check_progress("time_convergence", t_end)).execute()
                await self._check_done("time_convergence")
                if fine.get("status") == "error":
                    checks.append({"name": "time_convergence", "status": "error",
                                   "detail": f"the dt/2 rerun failed: {(fine.get('error') or {}).get('message')}"})
                else:
                  ch = _compare("time_convergence", series, fine.get("series", {}), keys, t_end,
                                ("rerun with every segment's step halved" if (c.grid and len(c.grid) > 1)
                                 else f"rerun at dt/2 = {dt / 2 * 1e3:g} ms"), time.perf_counter() - t0c)
                  if ch["status"] == "fail":
                      ch["remedy"] = {"label": f"The time step matters here. Re-run at {dt / 2 * 1e3:g} ms "
                                               f"(about twice as slow)?",
                                      "run_start": {"time": {"dt": f"{dt / 2 * 1e3:g} ms"}}}
                  checks.append(ch)
            if link and not one_way and n_ex > 1 and c.couple.get("exchange_check", True):
                t_w = min(0.5, t_end)
                t0c = time.perf_counter()
                lock = await Run(self.run_id + "-ex1", self.built, c, self.seats, self.surfaces,
                                 RunOptions(realtime=False, dt=dt, t_end=t_w, checks=False, exchange=dt,
                                            replay=list(self.input_log)),
                                 await self._check_progress("exchange_convergence", t_w)).execute()
                await self._check_done("exchange_convergence")
                if lock.get("status") == "error":
                    checks.append({"name": "exchange_convergence", "status": "error",
                                   "detail": f"the lockstep rerun failed: {(lock.get('error') or {}).get('message')}"})
                else:
                  ch = _compare("exchange_convergence", series, lock.get("series", {}), keys, t_w,
                                f"first {t_w:g} s rerun with inputs exchanged every step instead of every "
                                f"{n_ex * dt * 1e3:g} ms", time.perf_counter() - t0c)
                  if ch["status"] == "fail":
                      rtf_lock = t_w / max(lock.get("wall_s", 0.0), 1e-9)
                      ch["remedy"] = {"label": f"Sensor timing matters here ({ch['detail'].split('difference ')[1].split(' (')[0]} "
                                               f"difference). Re-run with exact {dt * 1e3:g} ms exchange? "
                                               f"{'Slower' if rtf_lock < 1 else 'Faster'} than real time ({rtf_lock:.2f}x measured).",
                                      "run_start": {"couple": {"exchange": f"{dt * 1e3:g} ms"}}}
                  checks.append(ch)
            if any(ch["status"] == "fail" for ch in checks[-2:] if ch["name"].endswith("convergence")):
                status = "failed_checks"
        mets = {}
        if c and c.metrics and arr.size:
            from anvil_lang.expr import StudyError as _SE
            from .study import eval_metric
            arrays_m = {n: arr[:, k] for k, n in enumerate(names)}
            arrays_m.update(c.values)
            for mt in c.metrics:
                try:
                    mets[mt["name"]] = eval_metric(mt["expr"], arrays_m)
                except (_SE, ValueError) as e:
                    mets[mt["name"]] = None
                    notes.append(f"metric {mt['name']!r}: {e}")
        reqs = []
        if c and c.requirements and arr.size:
            arrays = {n: arr[:, k] for k, n in enumerate(names)}
            arrays.update(c.values)
            from anvil_lang.expr import StudyError
            units = {s_["name"]: s_["unit"] for s_ in c.series() if s_.get("unit")}  # dimension-checks a literal side
            for r in c.requirements:
                try:
                    ok, detail = eval_requirement(r["expr"], arrays, units=units)
                    from .study import lhs_unit
                    reqs.append({"name": r["name"], "expr": r["text"], "status": "pass" if ok else "fail", "detail": detail,
                                 "value": float(detail.split(" ")[0]), "unit": lhs_unit(r["expr"], c.symtab)})
                except StudyError as e:
                    reqs.append({"name": r["name"], "expr": r["text"], "status": "error", "detail": str(e)})
        if status == "ok" and any(ch["status"] == "fail" for ch in checks if ch["name"] not in ("realtime",)):
            status = "failed_checks"
        return {"run_id": self.run_id, "status": status, "error": ({"message": str(err), "kind": err.kind} if err else None),
                "duration_s": sim_t, "frames": nrec, "dt": dt, "checks": checks, "checks_version": CHECKS_VERSION,
                "requirements": reqs, "metrics": mets, "notes": notes, "series": series, "wall_s": wall,
                "drives": drives,
                "inputs": self.input_log,
                "_poses": (insts, rec_pose[:npr], rec_pt[:npr])}


def _table_at(tb: dict, t: float) -> float:
    """A study table at time t, held at its end values beyond its ends.
    linear | step | minjerk (each segment 10s^3 - 15s^4 + 6s^5: rest, zero acceleration at every keyframe)
    | pchip (shape-preserving, no overshoot) | cubic (clamped spline: starts and ends at rest; may overshoot)."""
    ts, vs = tb["t"], tb["v"]
    mode = tb["interp"]
    if len(ts) == 1 or t <= ts[0]:
        return float(vs[0])
    if t >= ts[-1]:
        return float(vs[-1])
    if mode == "step":
        k = int(np.searchsorted(ts, t, side="right")) - 1
        return float(vs[max(0, min(k, len(vs) - 1))])
    if mode == "minjerk":
        k = int(np.searchsorted(ts, t, side="right")) - 1
        s_ = (t - ts[k]) / (ts[k + 1] - ts[k])
        return float(vs[k] + (vs[k + 1] - vs[k]) * (10 * s_ ** 3 - 15 * s_ ** 4 + 6 * s_ ** 5))
    if mode in ("pchip", "cubic"):
        f = tb.get("_f")
        if f is None:
            from scipy.interpolate import CubicSpline, PchipInterpolator
            f = PchipInterpolator(ts, vs) if mode == "pchip" else CubicSpline(ts, vs, bc_type="clamped")
            tb["_f"] = f
        return float(f(t))
    return float(np.interp(t, ts, vs))


def _stops_check(at_limit: dict, touches: dict, dt: float, run_s: float) -> dict:
    """seat_limits, per freedom: which end of which seat, its value, when first reached and for how long;
    and stops made by contact with a third part (an arm meeting a post), with the seat's angle or position
    at the first touch. `stops` carries the same as data."""
    parts, stops = [], []
    for (sid, fr, end), (n, t1, val) in at_limit.items():
        unit = "rad" if fr == "turn" else "m"
        held = n * dt
        how = "the whole run" if held >= run_s - 2 * dt and t1 <= 2 * dt else f"from t = {t1:.3f} s, {held:.3f} s in all"
        parts.append(f"{sid} {fr} at its {end} end stop ({val:.4g} {unit}) {how}")
        stops.append({"seat": sid, "freedom": fr, "end": end, "value": val, "unit": unit, "first_t": t1, "held_s": held,
                      "by": "seat limit"})
    for (mv, ot, sid), (t1, val, n, fn) in sorted(touches.items(), key=lambda kv: kv[1][0]):
        unit = "rad" if fn == "angle" else "m"
        at = f", with {sid} at {val:.4g} {unit}" if val is not None else ""
        parts.append(f"{mv} meets {ot} (a stop outside the seat) at t = {t1:.3f} s{at}; in contact {n * dt:.3f} s")
        stops.append({"seat": sid, "freedom": "turn" if fn == "angle" else "slide", "value": val, "unit": unit,
                      "first_t": t1, "held_s": n * dt, "by": f"contact {mv} / {ot}"})
    return {"name": "seat_limits", "status": "info", "detail": "; ".join(parts) or "no end stops reached",
            "stops": stops}


def _free_parts_check(b: Built, seats: list[dict], rec_pose, insts: list[str], declared: list[str] | None = None) -> dict:
    """Unseated parts are free bodies. A part the study declares free (a projectile) is fine; any
    other one is asked about, with how far it moved: a part the user believes is mounted but that
    motion did not seat falls, and no other check would notice. A warning that fired on every
    projectile demo would train people to ignore it, hence the declaration."""
    declared = set(declared or [])
    undeclared = [i for i in b.free if i not in declared]
    if not undeclared:
        ok = sorted(declared & set(b.free))
        return {"name": "free_parts", "status": "pass",
                "detail": "every part is seated or grounded" + (f"; free by design: {', '.join(ok)}" if ok else "")}
    msgs = []
    for i in undeclared:
        k = insts.index(i)
        if len(rec_pose):
            p = np.asarray(rec_pose)[:, 7 * k:7 * k + 3]
            fall = float(p[0, 2] - p[:, 2].min())
            moved = float(np.max(np.linalg.norm(p - p[0], axis=1)))
            what = f"fell {fall:.3g} m" if fall > 0.5 * moved else f"moved {moved:.3g} m"
        else:
            what = "is free"
        msgs.append(f"{i} isn't seated in anything and {what}: was it meant to sit in something? "
                    f"(if it is meant to fly, list it in the study's \"free\")")
    return {"name": "free_parts", "status": "warn", "detail": "; ".join(msgs)}


def _seat_probe(d, built: Built, faces: dict, pairs: dict, lost: dict, t: float) -> None:
    from .seats import recognise
    poses = {i: Pose(d.xpos[bid], d.xquat[bid]) for i, bid in built.body_of.items()}
    grounded = [i for i in poses if built.model.body_parentid[built.body_of[i]] == 0
                and built.model.body_jntnum[built.body_of[i]] == 0]
    now = {(s_.a, s_.b) for s_ in recognise(poses, faces, grounded)[0]}
    now |= {(b_, a_) for a_, b_ in now}
    for pair, sid in pairs.items():
        if pair not in now and sid not in lost:
            lost[sid] = t


def _compare(name: str, main: dict, other: dict, keys: list[str], t_win: float, how: str, cost_s: float) -> dict:
    """Worst difference of the declared outputs between two runs over [0, t_win], as a fraction
    of each output's largest magnitude over both runs (anvil-lang's relative_change_series, the
    measure the engine uses too); fails above 1 %."""
    worst, worst_key = -1.0, None
    for k in keys:
        a, b = main.get(k), other.get(k)
        if not a or not b or not a["t"] or not b["t"]:
            continue
        ta, va = np.asarray(a["t"]), np.asarray(a["v"], float)
        tb, vb = np.asarray(b["t"]), np.asarray(b["v"], float)
        m = ta <= t_win - 1e-12
        if not m.any():
            continue
        from anvil_lang.convergence import relative_change_series  # one measure with the engine (F22)
        mb = tb <= t_win + 1e-12
        e = float(relative_change_series(ta[m], va[m], tb[mb], vb[mb]))
        if e > worst:
            worst, worst_key = e, k
    if worst_key is None:
        if keys and all(k in main and k in other for k in keys):
            return {"name": name, "status": "pass", "detail": f"{how}: identical; check cost {cost_s:.1f} s"}
        missing = [k for k in keys if k not in main or k not in other][:3]
        return {"name": name, "status": "not_run", "detail": f"no declared outputs to compare (missing {missing})"}
    return {"name": name, "status": "pass" if worst <= 0.01 else "fail",
            "detail": f"{how}: largest difference {100 * worst:.3f} % ({worst_key}); limit 1 %; check cost {cost_s:.1f} s"}


def _seat_mu(seat: dict, surfaces: list[dict]) -> tuple[float | None, str]:
    """The Coulomb mu for a seat from its faces' surface conditions. A greased or oiled face
    lubricates the pair (the lowest such value wins); otherwise the highest dry value. A record
    with only a static coefficient published is used as kinetic, and the source says so: kinetic
    is usually lower, so this overstates friction rather than dropping it (anvil-lang 959c969
    records, e.g. greased brass on steel, publish static only)."""
    from .surfaces import resolve
    refs = {(f["instance"], f["face"]) for f in seat.get("faces", [])}
    cands = []
    for s_ in resolve(surfaces):
        if (s_.get("instance"), s_.get("face")) not in refs:
            continue
        mu, note = s_.get("mu_kinetic"), ""
        if mu is None and s_.get("mu_static") is not None:
            mu, note = s_["mu_static"], " (static coefficient used as kinetic: no kinetic value published)"
        if mu is None:
            continue
        src = (s_.get("source") or s_.get("record") or s_.get("condition") or "surface") + note
        lub = str(s_.get("condition") or s_.get("record") or "").lower()
        cands.append((float(mu), src, any(w in lub for w in ("grease", "oil", "lubric"))))
    if not cands:
        return None, ""
    lub = [c for c in cands if c[2]]
    if lub:
        mu, src, _ = min(lub, key=lambda c: c[0])
        return mu, src
    mu, src, _ = max(cands, key=lambda c: c[0])
    return mu, src


def write_run(dirpath: Path, result: dict) -> None:
    from .records import write_run as _w
    _w(dirpath, result)