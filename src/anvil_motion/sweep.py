"""Conditions and sweeps (CONTRACT section 54).

A condition is a named change to one run that edits neither the project nor the
study: a parameter or constant value, a point load, a surface condition, gravity,
the firmware exchange interval or the time step. `apply_conditions` makes the
changed (spec, study, options) and is pure, so a sweep point is a plain function
of its conditions and runs in a worker process.
"""

from __future__ import annotations

import asyncio
import copy
import itertools
import math
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable

import numpy as np

from .spatial import Pose, axis_angle_quat

TRUST_CHECKS = ("seat_kept", "penetration", "energy_balance", "loop_gap")
KINDS = ("parameter", "constant", "load", "surface", "gravity", "exchange", "time")
MAX_PARALLEL = 5  # anvil-motion.service has 1 GiB; a worker peaks at 113-142 MB (measured)


class ConditionError(Exception):
    pass


def _q(v: Any, where: str):
    from anvil_lang import units as U
    try:
        return U.quantity(v).to_base_units()
    except Exception as e:
        raise ConditionError(f"{where}: cannot read {v!r} as a quantity: {e}") from None


def _si(v: Any, unit: str, where: str) -> float:
    q = _q(v, where)
    from anvil_lang import units as U
    if q.dimensionality != U.dim(unit):
        raise ConditionError(f"{where}: {v!r} is not in {unit}")
    return float(q.to(unit).magnitude) if unit else float(q.magnitude)


def apply_conditions(spec: dict, study: dict | None, conditions: list[dict]) -> tuple[dict, dict | None, dict]:
    """-> (spec, study, model options), deep-copied and changed."""
    spec = copy.deepcopy(spec)
    study = copy.deepcopy(study) if study else None
    options: dict = {}
    insts = {i["id"]: i for i in spec.get("instances", [])}
    for k, c in enumerate(conditions or []):
        kind = c.get("kind")
        w = f"condition {k} ({kind})"
        if kind not in KINDS:
            raise ConditionError(f"{w}: unknown kind; one of {', '.join(KINDS)}")
        if kind in ("parameter", "constant"):
            if study is None:
                raise ConditionError(f"{w}: needs a study")
            name = c.get("name")
            if kind == "parameter":
                params = study.setdefault("parameters", {})
                if name not in params:
                    raise ConditionError(f"{w}: the study has no parameter {name!r}")
                p = params[name]
                params[name] = {**(p if isinstance(p, dict) else {}), "value": c["value"]}
                params[name].pop("unit", None)
            else:
                cs = [x for x in study.get("constants", []) if x["name"] == name]
                if not cs:
                    raise ConditionError(f"{w}: the study has no constant {name!r}")
                cs[0]["value"] = c["value"]
                cs[0]["source"] = f"{cs[0].get('source', '')} (condition: {c['value']})"
        elif kind == "load":
            inst = insts.get(c.get("instance"))
            if inst is None:
                raise ConditionError(f"{w}: no instance {c.get('instance')!r}")
            m_add = _si(c["mass"], "kg", w)
            if m_add < 0:
                raise ConditionError(f"{w}: mass must not be negative")
            p = np.asarray(c.get("at", inst.get("com", [0, 0, 0])), float)
            m0, c0 = float(inst["mass"]), np.asarray(inst.get("com", [0, 0, 0]), float)
            I0 = np.asarray(inst["inertia"], float)
            m1 = m0 + m_add
            c1 = (m0 * c0 + m_add * p) / m1
            # parallel axis: both bodies' inertia moved to the new com; the point mass has none of its own
            d0, dp = c0 - c1, p - c1
            I1 = I0 + m0 * (np.dot(d0, d0) * np.eye(3) - np.outer(d0, d0)) + m_add * (np.dot(dp, dp) * np.eye(3) - np.outer(dp, dp))
            inst["mass"], inst["com"], inst["inertia"] = m1, c1.tolist(), I1.tolist()
        elif kind == "surface":
            from .surfaces import surfaces_list
            recs = {r["id"]: r for r in surfaces_list()}
            cond = c.get("condition") or c.get("record")
            faces = c.get("faces") or []
            surf = [s_ for s_ in spec.get("surfaces", []) if not (s_.get("instance") == c.get("instance") and s_.get("face") in faces)]
            if cond != "dry":
                r = recs.get(cond)
                if r is None:
                    raise ConditionError(f"{w}: no surface record {cond!r}; surfaces.list has {', '.join(sorted(recs))}")
                for f in faces:
                    surf.append({"instance": c.get("instance"), "face": f, "condition": cond,
                                 "mu_kinetic": r.get("mu_kinetic"), "mu_static": r.get("mu_static"),
                                 "source": r.get("source")})
            spec["surfaces"] = surf
        elif kind == "gravity":
            if "vector" in c:
                options["gravity"] = [_si(v, "m/s^2", w) if isinstance(v, str) else float(v) for v in c["vector"]]
            elif "tilt" in c:
                t = c["tilt"]
                ang = _si(t["angle"], "rad", w) if isinstance(t["angle"], str) else float(t["angle"])
                R = Pose([0, 0, 0], axis_angle_quat(t.get("axis", [1, 0, 0]), ang)).R
                options["gravity"] = (R @ np.array([0, 0, -9.81])).tolist()
            else:
                raise ConditionError(f"{w}: give vector or tilt")
        elif kind == "exchange":
            if study is None or not study.get("couple"):
                raise ConditionError(f"{w}: the study is not coupled to firmware")
            study["couple"]["exchange"] = c["value"]
        elif kind == "time":
            if study is None:
                raise ConditionError(f"{w}: needs a study")
            tb = study.setdefault("time", {})
            for key in ("dt", "end"):
                if key in c:
                    tb[key] = c[key]
    return spec, study, options


def _axis_word(v) -> str:
    v = [float(x) for x in v]
    for name, e in (("x", (1, 0, 0)), ("y", (0, 1, 0)), ("z", (0, 0, 1))):
        if all(abs(a - b) < 1e-9 for a, b in zip(v, e)):
            return name
        if all(abs(a + b) < 1e-9 for a, b in zip(v, e)):
            return "-" + name
    return "(" + ", ".join(f"{x:g}" for x in v) + ")"


def label(c: dict, study: dict | None = None) -> str:
    """A plain label for a condition or an axis: the request's own "label" if it gave one."""
    if c.get("label"):
        return str(c["label"])
    k = c.get("kind")
    if k == "parameter":
        p = ((study or {}).get("parameters") or {}).get(c.get("name"), {})
        return str(p.get("label") if isinstance(p, dict) and p.get("label") else c.get("name"))
    if k == "constant":
        return str(c.get("name"))
    if k == "load":
        at = c.get("at")
        return f"load on {c.get('instance')}" + (f" at ({', '.join(f'{x:g}' for x in at)}) m" if at else "")
    if k == "surface":
        return f"surface of {c.get('instance')}"
    if k == "gravity":
        if "tilt" in c:
            return f"tilt about {_axis_word((c['tilt'] or {}).get('axis', [1, 0, 0]))}"
        return "gravity"
    if k == "exchange":
        return "firmware exchange interval"
    if k == "time":
        return "time step" if "dt" in c else "duration"
    return str(k)


def describe(c: dict) -> str:
    k = c.get("kind")
    if k in ("parameter", "constant"):
        return f"{c['name']} = {c.get('value', '...')}"
    if k == "load":
        return f"{c.get('mass', 'load')} on {c['instance']} at {c.get('at')}"
    if k == "surface":
        return f"{c.get('instance')} {','.join(c.get('faces', []))} {c.get('condition') or c.get('record')}"
    if k == "gravity":
        return f"gravity {c.get('vector') or c.get('tilt')}"
    return f"{k} {c.get('value') or {x: c[x] for x in ('dt', 'end') if x in c}}"


# ------------------------------------------------------------------ one point (worker process)

def run_point(spec: dict, study: dict | None, conditions: list[dict], duration: float | None = None,
              convergence: bool = True) -> dict:
    """One sweep point, start to end. Runs in a worker process: imports happen here."""
    from .assembly import load
    from .run import Run, RunOptions
    from .study import compile_study
    from anvil_lang.expr import StudyError
    try:
        sp, st, opts = apply_conditions(spec, study, conditions)
        asm = load(sp, opts)
        c = compile_study(st, asm.seat_map, asm.instance_ids) if st else None
        res = asyncio.run(Run("pt", asm.built, c, asm.seats, sp.get("surfaces", []),
                              RunOptions(realtime=False, t_end=duration if not c else None, convergence=convergence),
                              faces=asm.faces).execute())
    except (ConditionError, StudyError) as e:
        return {"status": "error", "error": str(e), "trusted": False, "metrics": {}, "requirements": [], "checks_failed": []}
    failed = [ch["name"] for ch in res["checks"] if ch["status"] == "fail"]
    conv = {ch["name"]: ch["status"] for ch in res["checks"] if ch["name"].endswith("_convergence")}
    trusted = res["status"] != "error" and not any(n in TRUST_CHECKS for n in failed)
    return {"status": res["status"], "error": (res.get("error") or {}).get("message"), "trusted": trusted,
            "metrics": res.get("metrics", {}), "requirements": [{k: r[k] for k in ("name", "status", "detail")} for r in res["requirements"]],
            "checks_failed": failed, "wall_s": res.get("wall_s"), "convergence_checks": conv}


# ------------------------------------------------------------------ sweeps

def axis_values(axis: dict) -> list[Any]:
    """The values of an axis, as strings with units (or numbers) the condition accepts."""
    if "values" in axis:
        return list(axis["values"])
    r = axis.get("range")
    if not r:
        raise ConditionError(f"axis {describe(axis)}: give values or range")
    steps = int(r.get("steps", 5))
    if steps < 2:
        raise ConditionError("range.steps must be at least 2")
    lo, hi = _q(r["from"], "range.from"), _q(r["to"], "range.to")
    if lo.dimensionality != hi.dimensionality:
        raise ConditionError(f"range: from {r['from']!r} and to {r['to']!r} differ in dimension")
    unit = str(lo.units)
    return [f"{v} {unit}" if unit != "dimensionless" else v for v in np.linspace(lo.magnitude, hi.magnitude, steps)]


def _value_key(axis: dict) -> str:
    return {"load": "mass"}.get(axis["kind"], "value")


def point_conditions(axes: list[dict], combo: tuple) -> list[dict]:
    out = []
    for ax, v in zip(axes, combo):
        c = {k: x for k, x in ax.items() if k not in ("values", "range")}
        if ax["kind"] == "gravity" and "tilt" in ax:
            c["tilt"] = {**ax["tilt"], "angle": v}
        else:
            c[_value_key(ax)] = v
        out.append(c)
    return out


def _num(v) -> float:
    if isinstance(v, (int, float)):
        return float(v)
    return float(_q(v, "axis value").magnitude)


class Sweep:
    def __init__(self, sweep_id: str, spec: dict, study: dict | None, conditions: list[dict], axes: list[dict],
                 mode: str, parallel: int, notify: Callable | None):
        if mode not in ("grid", "boundary"):
            raise ConditionError("mode is grid or boundary")
        if mode == "boundary" and len(axes) != 1:
            raise ConditionError("boundary mode takes exactly one axis")
        if not axes:
            raise ConditionError("a sweep needs at least one axis")
        if parallel > MAX_PARALLEL:
            raise ConditionError(f"parallel {parallel} > {MAX_PARALLEL}: workers share anvil-motion's 1 GiB "
                                 "(113-142 MB each, measured)")
        self.id, self.spec, self.study, self.base = sweep_id, spec, study, conditions or []
        self.axes, self.mode, self.parallel, self.notify = axes, mode, max(1, parallel), notify
        self.values = [axis_values(a) for a in axes]
        self.points: list[dict] = []
        self.stopped = False
        self.status = "running"
        self.boundaries: list[dict] = []
        self.done = 0
        self.total = math.prod(len(v) for v in self.values)

    async def _run_many(self, pool, combos: list[tuple], convergence: Callable[[tuple], bool] | bool = True,
                        replace: bool = False) -> list[dict]:
        loop = asyncio.get_running_loop()

        async def one(combo):
            if self.stopped:
                return None
            conds = self.base + point_conditions(self.axes, combo)
            conv = convergence(combo) if callable(convergence) else convergence
            t0 = loop.time()
            r = await loop.run_in_executor(pool, run_point, self.spec, self.study, conds, None, conv)
            pt = {"values": list(combo), "conditions": conds, "_conv_ran": conv, **r}
            if replace:
                self.points = [p for p in self.points if p["values"] != list(combo)]
            self.points.append(pt)
            self.done += 1
            if self.notify:
                per = (loop.time() - t0)
                await self.notify("sweep.progress", {"sweep_id": self.id, "done": self.done, "of": self.total,
                                                     "eta_s": per * max(0, self.total - self.done) / self.parallel,
                                                     "last": {k: pt[k] for k in ("values", "status", "trusted", "metrics", "requirements")}})
            return pt

        return [p for p in await asyncio.gather(*[one(c) for c in combos]) if p is not None]

    async def execute(self) -> dict:
        import multiprocessing as mp
        from .child import oom_first
        with ProcessPoolExecutor(max_workers=self.parallel, mp_context=mp.get_context("spawn"), initializer=oom_first) as pool:
            grid = list(itertools.product(*self.values))
            # Convergence rule (CONTRACT 54.3 / 56): convergence checks run at each axis's extremes
            # (the other axes at their middle value) and at both points of every pair where a
            # requirement flips; a failed one spreads to its axis neighbours; every other point is
            # "inherited" from the checked points on its axis line.
            await self._run_many(pool, grid, convergence=lambda cb: cb in self._extremes())
            if not self.stopped:
                await self._check_flip_pairs(pool)
            if not self.stopped:
                await self._spread_failed(pool)
            if self.mode == "boundary" and not self.stopped:
                await self._boundaries(pool)
        self.status = "stopped" if self.stopped else "ok"
        if self.notify:
            await self.notify("sweep.done", {"sweep_id": self.id, "status": self.status, "points": len(self.points)})
        return self.result()

    def _extremes(self) -> set:
        mids = [v[len(v) // 2] for v in self.values]
        out = set()
        for i, vals in enumerate(self.values):
            for v in (vals[0], vals[-1]):
                cb = list(mids)
                cb[i] = v
                out.add(tuple(cb))
        return out

    def _line_neighbours(self, combo: tuple) -> list[tuple]:
        out = []
        for i, vals in enumerate(self.values):
            if combo[i] not in vals:
                continue
            k = vals.index(combo[i])
            for kk in (k - 1, k + 1):
                if 0 <= kk < len(vals):
                    cb = list(combo)
                    cb[i] = vals[kk]
                    out.append(tuple(cb))
        return out

    def _req_state(self, p: dict, name: str) -> str:
        if not p["trusted"]:
            return "untrusted"
        r = next((r for r in p["requirements"] if r["name"] == name), None)
        return r["status"] if r else "untrusted"

    async def _check_flip_pairs(self, pool) -> None:
        by = {tuple(p["values"]): p for p in self.points}
        names = sorted({r["name"] for p in self.points for r in p["requirements"]})
        todo = set()
        for combo, p in by.items():
            for nb in self._line_neighbours(combo):
                q = by.get(nb)
                if q is None:
                    continue
                for n in names:
                    a, b = self._req_state(p, n), self._req_state(q, n)
                    if a != b and {a, b} <= {"pass", "fail"}:
                        todo |= {c for c in (combo, nb) if not by[c]["_conv_ran"]}
        if todo:
            self.total += len(todo)
            await self._run_many(pool, sorted(todo, key=str), convergence=True, replace=True)

    async def _spread_failed(self, pool) -> None:
        """A failed convergence check spreads to its axis neighbours, round after round, until the
        neighbours pass or the axis ends: a point is never inherited from a failed check."""
        for _ in range(max(len(v) for v in self.values)):
            by = {tuple(p["values"]): p for p in self.points}
            todo = set()
            for combo, p in by.items():
                if p["_conv_ran"] and any(st == "fail" for st in p.get("convergence_checks", {}).values()):
                    todo |= {nb for nb in self._line_neighbours(combo) if nb in by and not by[nb]["_conv_ran"]}
            if not todo or self.stopped:
                return
            self.total += len(todo)
            await self._run_many(pool, sorted(todo, key=str), convergence=True, replace=True)

    async def _boundaries(self, pool) -> None:
        names = sorted({r["name"] for p in self.points for r in p["requirements"]})
        span = abs(_num(self.values[0][-1]) - _num(self.values[0][0]))
        unit_str = None
        v0 = self.values[0][0]
        if isinstance(v0, str):
            unit_str = str(_q(v0, "axis").units)
        for name in names:
            pts = sorted(self.points, key=lambda p: _num(p["values"][0]))

            def state(p):
                if not p["trusted"]:
                    return "untrusted"
                r = next((r for r in p["requirements"] if r["name"] == name), None)
                return r["status"] if r else "untrusted"

            seq = [(p, state(p)) for p in pts]
            crossings = []
            trusted = [(p, s) for p, s in seq if s in ("pass", "fail")]
            for (pa, sa), (pb, sb) in zip(trusted, trusted[1:]):
                if sa == sb:
                    continue
                ia, ib = pts.index(pa), pts.index(pb)
                if any(state(p) == "untrusted" for p in pts[ia + 1:ib]):
                    crossings.append({"unresolved": "an untrusted point lies between the last pass and the first fail "
                                                     "(its checks failed), so the flip cannot be placed",
                                      "bracket": [pa["values"][0], pb["values"][0]]})
                    continue
                a, b = _num(pa["values"][0]), _num(pb["values"][0])
                res = {"direction": f"{sa}->{sb}"}
                while abs(b - a) > 0.01 * span and not self.stopped:
                    mid = (a + b) / 2
                    mv = f"{mid} {unit_str}" if unit_str and unit_str != "dimensionless" else mid
                    self.total += 1
                    [pm] = await self._run_many(pool, [(mv,)], convergence=True)
                    sm = state(pm)
                    if sm == "untrusted":
                        res["unresolved"] = f"a bisection point at {mv} failed its checks ({', '.join(pm['checks_failed']) or pm['status']})"
                        break
                    if sm == sa:
                        a = mid
                    else:
                        b = mid
                fmt = (lambda x: f"{x:.6g} {unit_str}") if unit_str and unit_str != "dimensionless" else (lambda x: f"{x:.6g}")
                res["bracket"] = [fmt(a), fmt(b)]
                if "unresolved" not in res:
                    res["value"] = fmt((a + b) / 2)
                crossings.append(res)
            self.boundaries.append({"requirement": name, "axis": label(self.axes[0], self.study), "flips": len(crossings),
                                    "crossings": crossings,
                                    "summary": _summary(name, seq, crossings)})

    def _fmt_value(self, v) -> dict:
        if isinstance(v, (int, float)):
            return {"value": float(v), "unit": "", "text": f"{v:.6g}"}
        q = _q(v, "axis value")
        unit = "" if str(q.units) == "dimensionless" else f"{q.units:~}"
        return {"value": float(f"{q.magnitude:.12g}"), "unit": unit, "text": f"{q.magnitude:.6g} {unit}".strip()}

    def result(self) -> dict:
        pts = sorted(self.points, key=lambda p: [_num(v) for v in p["values"]])
        index = {tuple(p["values"]): i for i, p in enumerate(pts)}
        any_conv = any(p.get("convergence_checks") for p in pts)
        out_pts = []
        for i, p in enumerate(pts):
            q = {k: v for k, v in p.items() if not k.startswith("_")}
            q["index"] = i
            q["values"] = [self._fmt_value(v) for v in p["values"]]
            if not any_conv:
                q["convergence"] = "not_requested"  # the study asks for no convergence check
            elif p["_conv_ran"]:
                q["convergence"] = "checked"
            else:
                # inherit from the nearest checked points on each axis line through this point
                inh = []
                for i_ax, vals in enumerate(self.values):
                    if p["values"][i_ax] not in vals:
                        continue
                    k = vals.index(p["values"][i_ax])
                    for step in (-1, 1):
                        kk = k + step
                        while 0 <= kk < len(vals):
                            cb = list(p["values"])
                            cb[i_ax] = vals[kk]
                            j = index.get(tuple(cb))
                            if j is not None and pts[j]["_conv_ran"]:
                                inh.append(j)
                                break
                            kk += step
                failed_src = [j for j in inh if any(st == "fail" for st in pts[j].get("convergence_checks", {}).values())]
                q["convergence"] = "inherited" if inh and not failed_src else "unverified"
                q["inherits_from"] = sorted(set(inh))
            out_pts.append(q)
        return {"sweep_id": self.id, "status": self.status, "mode": self.mode,
                "axes": [{"condition": describe(a), "label": label(a, self.study), "kind": a.get("kind"),
                          "values": [self._fmt_value(x) for x in v]}
                         for a, v in zip(self.axes, self.values)],
                "points": out_pts, "boundaries": self.boundaries}


def _summary(name: str, seq, crossings) -> str:
    if not crossings:
        sts = {s for _, s in seq}
        return f"{name}: {'/'.join(sorted(sts))} over the whole range; no flip"
    parts = []
    for c in crossings:
        if "value" in c:
            parts.append(f"{c['direction']} at about {c['value']} (between {c['bracket'][0]} and {c['bracket'][1]})")
        else:
            parts.append(f"unresolved between {c['bracket'][0]} and {c['bracket'][1]}: {c['unresolved']}")
    return f"{name}: {len(crossings)} flip{'s' if len(crossings) > 1 else ''}: " + "; ".join(parts)


def default_parallel(study: dict | None) -> int:
    """3 workers (510 MB in 1 GiB, measured); 2 for firmware-coupled points (anvil-circuits-13:
    2 sessions are free, 4 only on a quiet box, never more than 6)."""
    if study and study.get("couple"):
        return 2
    return 3 if (os.cpu_count() or 2) >= 4 else 1
