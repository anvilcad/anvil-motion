"""Motion studies: study-language documents compiled into one fast per-step function.

The language (parse, units, dimension check) is anvil-lang. What this module adds
is motion's provider (CONTRACT section 51.4): symbols that read the mechanism every
step, and `apply` entries that act on it.

Interim: anvil-lang step 2 will ship compile(study, providers) -> System with
evaluate/rhs (agreed with anvil-f8). Until then this file holds a small compiler
of the same shape, so the swap deletes code rather than changing the runner.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import sympy as sp
from anvil_lang import expr as E
from anvil_lang import system
from anvil_lang import units as U

# ---------------------------------------------------------------- provider symbols

SEAT_FNS = {"angle": "rad", "omega": "rad/s", "pos": "m", "vel": "m/s", "reaction": "N"}
POINT_FNS = {"pos_x": "m", "pos_y": "m", "pos_z": "m", "vel_x": "m/s", "vel_y": "m/s", "vel_z": "m/s"}
PAIR_FNS = {"length": "m", "rate": "m/s"}
PIN_ATTRS = {"pulse": "s", "duty": "", "level": ""}
REACTOR_ATTRS = {"p": "Pa", "T": "K", "V": "m**3"}
PREFIX = "__mo"

_SEAT_RE = re.compile(r"\b(angle|omega|pos|vel|reaction)\(\s*([A-Za-z_][\w\-]*[/~][A-Za-z_][\w\-]*(?:#\d+)?)\s*\)")
_POINT = r"([A-Za-z_][\w\-]*)(?:@\[\s*([^\]]*)\])?"
_POINT_RE = re.compile(r"\b(pos_x|pos_y|pos_z|vel_x|vel_y|vel_z)\(\s*" + _POINT + r"\s*\)")
_PAIR_RE = re.compile(r"\b(length|rate)\(\s*" + _POINT + r"\s*,\s*" + _POINT + r"\s*\)")
_CONTROL_RE = re.compile(r"\bcontrol\(\s*\"([A-Za-z_]\w*)\"\s*\)")
_TABLE_RE = re.compile(r"\btable\(\s*\"([A-Za-z_]\w*)\"\s*\)")
_PIN_RE = re.compile(r"\bpin\(\s*\"([A-Za-z0-9_]+)\"\s*\)\.(pulse|duty|level)\b")


def _pt(inst: str, coords: str | None) -> tuple[str, tuple[float, float, float] | None]:
    if coords is None:
        return inst, None
    try:
        v = tuple(float(c) for c in coords.split(","))
    except ValueError:
        raise E.StudyError(f"point {inst}@[{coords}]: coordinates must be numbers in metres (part frame)") from None
    if len(v) != 3:
        raise E.StudyError(f"point {inst}@[{coords}]: needs three coordinates")
    return inst, v  # type: ignore[return-value]


Input = system.Input  # one per-step value read from the mechanism, the firmware or a reactor


class Provider(system.Provider):
    """Motion's symbols: seats, points, pairs of points, firmware pins and reactors."""

    prefix = PREFIX

    def __init__(self, seats: dict[str, dict], instances: set[str], reactors: set[str],
                 controls: dict[str, dict] | None = None, tables: dict[str, dict] | None = None):
        super().__init__()
        self.seats = seats
        self.instances = instances
        self.reactors = reactors
        self.controls = controls or {}
        self.tables = tables or {}

    def _slot(self, kind, fn, args, unit, label) -> str:
        return self.slot(kind, fn, args, unit, label)

    def _inst(self, i: str, where: str) -> str:
        if i not in self.instances:
            raise E.StudyError(f"{i!r} is not an instance of the assembly", where=where)
        return i

    def rewrite(self, text: str, where: str) -> str:
        def seat(m):
            fn, sid = m.group(1), m.group(2)
            s = self.seats.get(sid)
            if s is None:
                raise E.StudyError(f"seat {sid!r} does not exist; seats: {', '.join(sorted(self.seats)) or 'none'}",
                                   where=where)
            if s.get("held"):
                raise E.StudyError(f"{fn}({sid}): both of this seat's parts are grounded, so it cannot move; "
                                   "un-ground one of them", where=where)
            ok = {"hinge": {"angle", "omega", "reaction"}, "cylindrical": {"angle", "omega", "pos", "vel", "reaction"},
                  "slider": {"pos", "vel", "reaction"}, "ball": {"reaction"}, "fixed": {"reaction"}}[s["kind"]]
            if fn not in ok:
                raise E.StudyError(f"{fn}({sid}): a {s['kind']} seat has no {fn}; it has {', '.join(sorted(ok))}",
                                   where=where)
            return self._slot("seat", fn, (sid,), SEAT_FNS[fn], m.group(0))

        def point(m):
            inst, c = _pt(self._inst(m.group(2), where), m.group(3))
            return self._slot("point", m.group(1), (inst, c), POINT_FNS[m.group(1)], m.group(0))

        def pair(m):
            a = _pt(self._inst(m.group(2), where), m.group(3))
            b = _pt(self._inst(m.group(4), where), m.group(5))
            return self._slot("pair", m.group(1), (a, b), PAIR_FNS[m.group(1)], m.group(0))

        def pin(m):
            return self._slot("pin", m.group(2), (m.group(1),), PIN_ATTRS[m.group(2)], m.group(0))

        def control(m):
            name = m.group(1)
            c = self.controls.get(name)
            if c is None:
                raise E.StudyError(f"control({name!r}) is not declared in the study's \"controls\"; "
                                   f"declared: {', '.join(sorted(self.controls)) or 'none'}", where=where)
            return self._slot("control", "value", (name,), c.get("unit", ""), m.group(0))

        def table(m):
            name = m.group(1)
            tb = self.tables.get(name)
            if tb is None:
                raise E.StudyError(f"table({name!r}) is not declared in the study's \"tables\"; "
                                   f"declared: {', '.join(sorted(self.tables)) or 'none'}", where=where)
            return self._slot("table", "value", (name,), tb["unit"], m.group(0))

        t = _CONTROL_RE.sub(control, text)
        t = _TABLE_RE.sub(table, t)
        t = _SEAT_RE.sub(seat, t)
        t = _PAIR_RE.sub(pair, t)
        t = _POINT_RE.sub(point, t)
        t = _PIN_RE.sub(pin, t)
        for r in self.reactors:
            t = re.sub(rf"\b{re.escape(r)}\.(p|T|V)\b",
                       lambda m, r=r: self._slot("reactor", m.group(1), (r,), REACTOR_ATTRS[m.group(1)], m.group(0)), t)
        if re.search(r"\bpos\(\s*[A-Za-z_][\w\-]*\s*\)", t):
            raise E.StudyError("pos(instance) is a vector; v1 takes scalars: use pos_x/pos_y/pos_z(instance) "
                               "or pos(seat)", "not_supported", where)
        return t


# ---------------------------------------------------------------- compile

TABLE_INTERP = ("linear", "step", "minjerk", "pchip", "cubic")


def _table_jumps(t: list, v: list, mode: str) -> dict:
    """Where a table's path is not smooth enough to prescribe a motion: a linear table's velocity jumps
    at its keyframes (and at its start, if it starts moving at once), a step table's position jumps.
    A prescribed drive meets an impulse there, so its peak at those times is the table's, not the
    mechanism's (trial2: +-20 N*m spikes on a 4.3 N*m stow)."""
    if len(t) < 2 or mode in ("minjerk", "pchip", "cubic"):
        return {}
    if mode == "step":
        return {"kind": "position", "at": [t[i] for i in range(1, len(t)) if v[i] != v[i - 1]]}
    slopes = [(v[i + 1] - v[i]) / (t[i + 1] - t[i]) for i in range(len(t) - 1)]
    tol = 1e-9 * max(1e-12, max(abs(x) for x in slopes))
    at = ([t[0]] if abs(slopes[0]) > tol else []) + \
         [t[i] for i in range(1, len(t) - 1) if abs(slopes[i] - slopes[i - 1]) > tol] + \
         ([t[-1]] if abs(slopes[-1]) > tol else [])
    return {"kind": "velocity", "at": at} if at else {}


APPLY_KINDS = ("torque", "force", "friction", "input", "prescribe")


@dataclass
class ApplyEntry:
    kind: str  # torque | force | force_between | friction | input | prescribe
    out: int  # index into the outputs
    on: str | None = None  # seat id
    between: tuple | None = None  # ((inst, pt), (inst, pt))
    to: dict | None = None  # circuits input target
    label: str = ""


@dataclass
class Compiled:
    y_names: list[str]
    y0: list[float]
    y_units: list[str]
    alg_names: list[str]
    alg_units: list[str]
    inputs: list[Input]
    fn: Callable  # fn(t, y, u) -> list: alg values, then dy/dt, then apply values
    applies: list[ApplyEntry]
    reactors: list[dict]
    requirements: list[dict]
    checks: list[str]
    t_end: float
    dt: float
    couple: dict | None
    values: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    metrics: list[dict] = field(default_factory=list)
    symtab: dict = field(default_factory=dict)
    free: list[str] = field(default_factory=list)  # parts the study means to fly free (projectiles)
    controls: dict = field(default_factory=dict)  # name -> declaration + default_si, range_si
    grid: list = field(default_factory=list)  # [(t_end_i, dt_i)], one per time segment
    time_notes: list = field(default_factory=list)  # defaults motion chose for the time block
    tables: dict = field(default_factory=dict)  # name -> {unit, t (s), v (SI), interp}

    def series(self) -> list[dict]:
        out = [{"name": n, "unit": u} for n, u in zip(self.alg_names, self.alg_units)]
        out += [{"name": n, "unit": u} for n, u in zip(self.y_names, self.y_units)]
        out += [{"name": i.label, "unit": _pretty(i.unit)} for i in self.inputs]
        for a in self.applies:
            if a.kind in ("torque", "force", "force_between"):
                out.append({"name": a.label, "unit": {"torque": "N*m", "force": "N", "force_between": "N"}[a.kind]})
            elif a.kind == "prescribe":
                rot = a.to["dof"] == "rot"
                out.append({"name": a.label, "unit": "rad" if rot else "m"})
                out.append({"name": a.to["name"], "unit": "N*m" if rot else "N"})
        return out


def _pretty(u: str) -> str:
    return u.replace("**", "^") if u else "1"


def _si_q(v: Any, params: dict, where: str):
    try:
        q = U.quantity(v, params)
    except Exception as e:
        raise E.StudyError(f"{where}: cannot read {v!r} as a quantity: {e}", where=where) from None
    return q.to_base_units()


def _unit_str(q) -> str:
    s = str(q.units)
    return "" if s == "dimensionless" else s


def compile_study(study: dict, seats: dict[str, dict], instances: set[str],
                  overrides: dict | None = None) -> Compiled:
    """anvil_lang.system compiles the language (parameters, constants, quantities, equations, units);
    motion adds its provider, checks what each apply entry and reactor expression means for the
    mechanism, and reads its own blocks (time, couple, checks, requirements, metrics)."""
    if study.get("kind", "motion") != "motion":
        raise E.StudyError(f"study {study.get('id')!r} is kind {study.get('kind')!r}, not motion")
    reactors = study.get("reactors", [])
    controls = {}
    for k, cdecl in enumerate(study.get("controls") or []):
        w = f"controls[{k}]"
        name = cdecl.get("name")
        if not name or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise E.StudyError(f"{w}: needs a name (letters, digits, _)", where=w)
        unit = cdecl.get("unit", "")
        lo, hi = (cdecl.get("range") or [None, None])
        to_si = (lambda v, unit=unit: float(U.quantity(f"{v} {unit}" if unit else f"{v}").to_base_units().magnitude))
        try:
            controls[name] = {**cdecl, "unit": unit, "default_si": to_si(cdecl.get("default", 0)),
                              "range_si": [to_si(lo) if lo is not None else None, to_si(hi) if hi is not None else None]}
        except Exception as e:
            raise E.StudyError(f"{w}: {e}", where=w) from None
    tables = {}
    for k, tdecl in enumerate(study.get("tables") or []):
        w = f"tables[{k}]"
        name = tdecl.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise E.StudyError(f"{w}: a table needs a name (an identifier)", where=w)
        unit = str(tdecl.get("unit", "1"))
        ts, vs = tdecl.get("t"), tdecl.get("v")
        if not isinstance(ts, list) or not isinstance(vs, list) or len(ts) != len(vs) or len(ts) < 1:
            raise E.StudyError(f"{w}: t and v are lists of the same length (t in seconds)", where=w)
        try:
            t_si = [float(U.quantity(str(x)).to("s").magnitude) if isinstance(x, str) else float(x) for x in ts]
            v_si = [float(U.quantity(f"{x} {unit}").to_base_units().magnitude) for x in vs]
        except Exception as e:
            raise E.StudyError(f"{w}: {e}", where=w) from e
        if any(b <= a for a, b in zip(t_si, t_si[1:])):
            raise E.StudyError(f"{w}: t must increase", where=w)
        mode = tdecl.get("interp", "linear")
        if mode not in TABLE_INTERP:
            raise E.StudyError(f"{w}: interp is one of {', '.join(TABLE_INTERP)}, not {mode!r}", where=w)
        tables[name] = {"unit": unit, "t": t_si, "v": v_si, "interp": mode, "jumps": _table_jumps(t_si, v_si, mode)}
    prov = Provider(seats, instances, {r["id"] for r in reactors}, controls, tables)

    # Every apply value and reactor expression goes to the System as an "extra": one fused function.
    extras: list[tuple[str, str]] = []
    plan: list[tuple[str, dict, str]] = []  # (what, the entry, where)
    for k, a in enumerate(study.get("apply") or []):
        w = f"apply[{k}]"
        kind = next((x for x in APPLY_KINDS if x in a), None)
        if kind is None:
            raise E.StudyError(f"{w}: needs one of {', '.join(APPLY_KINDS)}", where=w)
        if re.search(r"(?<![<>=!])=(?!=)", str(a[kind])):
            raise E.StudyError(f"{w}: an apply value is an expression, not an equation", where=w)
        extras.append((f"{kind}: {a[kind]}", str(a[kind])))
        plan.append(("apply", a, w))
    for r in reactors:
        if "volume" not in r:
            raise E.StudyError(f"reactor {r.get('id')}: needs volume (an expression in m^3)", where=f"reactor {r.get('id')}")
        for key in ("volume", "heat_loss"):
            if key in r:
                w = f"reactor {r['id']}.{key}"
                if re.search(r"(?<![<>=!])=(?!=)", str(r[key])):
                    raise E.StudyError(f"{w}: an expression, not an equation", where=w)
                extras.append((w, str(r[key])))
                plan.append((f"reactor_{key}", r, w))

    sysm = system.compile(study, prov, overrides, extras)

    applies: list[ApplyEntry] = []
    for k, ((what, a, w), d) in enumerate(zip(plan, sysm.extra_dims)):
        if what.startswith("reactor_"):
            unit = "m**3" if what == "reactor_volume" else "W"
            if d != U.dim(unit):
                raise E.StudyError(f"{w}: expected [{E.fmt_dim(U.dim(unit))}], got [{E.fmt_dim(d)}]", where=w)
            applies.append(ApplyEntry(what, k, on=a["id"], label=w))
            continue
        kind = next(x for x in APPLY_KINDS if x in a)
        entry = ApplyEntry(kind, k, label=f"{kind}: {a[kind]}")
        if kind == "input":
            entry.to = a.get("to")
            if not entry.to or "part" not in entry.to or "control" not in entry.to:
                raise E.StudyError(f"{w}: input needs to: {{part, control}}", where=w)
        elif "between" in a:
            if kind != "force":
                raise E.StudyError(f"{w}: 'between' takes a force", where=w)
            if d != U.dim("N"):
                raise E.StudyError(f"{w}: force is [{E.fmt_dim(d)}], expected newtons", where=w)
            pts = []
            for s_ in a["between"]:
                m = re.fullmatch(_POINT, s_.strip())
                if not m:
                    raise E.StudyError(f"{w}: {s_!r} is not instance or instance@[x,y,z]", where=w)
                pts.append(_pt(prov._inst(m.group(1), w), m.group(2)))
            entry.kind, entry.between = "force_between", tuple(pts)
        else:
            sid = a.get("on")
            if sid not in seats:
                raise E.StudyError(f"{w}: on = {sid!r} is not a seat; seats: {', '.join(sorted(seats)) or 'none'}", where=w)
            if seats[sid].get("held"):
                raise E.StudyError(f"{w}: seat {sid} joins two grounded parts, so it cannot move; un-ground one of them", where=w)
            sk = seats[sid]["kind"]
            entry.on = sid
            if kind == "friction":
                kind_dim = "N*m" if sk in ("hinge", "ball") else "N"
                if sk == "cylindrical" and d == U.dim("N*m"):
                    kind_dim = "N*m"  # rotation; newtons go to the slide
                entry.to = {"dof": "rot" if kind_dim == "N*m" else "trans"}
            elif kind == "prescribe":
                # a seat's freedom follows the expression; the drive it took is recorded as its own series
                if sk in ("ball", "fixed"):
                    raise E.StudyError(f"{w}: a {sk} seat has no single freedom to prescribe", where=w)
                if d == U.dim("m"):
                    dof = "trans"
                elif d == U.dim("rad"):
                    dof = "rot"
                else:
                    raise E.StudyError(f"{w}: prescribe an angle (rad, deg) or a position (m); got "
                                       f"[{E.fmt_dim(d)}]", where=w)
                if (dof == "rot" and sk == "slider") or (dof == "trans" and sk == "hinge"):
                    raise E.StudyError(f"{w}: a {sk} seat {'slides' if sk == 'slider' else 'turns'}; this expression is "
                                       f"{'an angle' if dof == 'rot' else 'a length'}", where=w)
                name = a.get("name") or f"drive_{k}"
                if not re.fullmatch(r"[A-Za-z_]\w*", name):
                    raise E.StudyError(f"{w}: name {name!r} must be an identifier (it names the drive series)", where=w)
                entry.to = {"dof": dof, "name": name}
                kind_dim = None
            elif kind == "torque":
                if sk not in ("hinge", "cylindrical"):
                    raise E.StudyError(f"{w}: a torque needs a hinge or cylindrical seat; {sid} is {sk}", where=w)
                kind_dim = "N*m"
            else:
                if sk not in ("slider", "cylindrical"):
                    raise E.StudyError(f"{w}: a force on a seat needs a slider or cylindrical seat; {sid} is {sk}. "
                                       "For a force between two points use 'between'", where=w)
                kind_dim = "N"
            if kind_dim is not None and d != U.dim(kind_dim):
                raise E.StudyError(f"{w}: a {kind} on a {sk} seat is [{E.fmt_dim(U.dim(kind_dim))}], "
                                   f"got [{E.fmt_dim(d)}]", where=w)
        applies.append(entry)

    time_notes: list[str] = []
    grid = time_grid(study.get("time") or {}, sysm.pparams, time_notes)
    for k, (t_e, dt_k) in enumerate(grid):
        if not (1e-5 <= dt_k <= 0.01):
            span = t_e - (grid[k - 1][0] if k else 0.0)
            raise E.StudyError(f"time: a {dt_k * 1e3:.4g} ms step{' in segment ' + str(k + 1) if len(grid) > 1 else ''} "
                               f"({span:g} s / {round(span / dt_k)} steps); motion steps physics at 10 us .. 10 ms: "
                               "give more steps or a smaller dt", where="time")
    t_end, dt = grid[-1][0], grid[0][1]
    mets = []
    for k, mt in enumerate(study.get("metrics") or []):
        mets.append({"name": mt if isinstance(mt, str) else mt.get("name", mt["expr"]),
                     "expr": prov.rewrite(mt if isinstance(mt, str) else mt["expr"], f"metric {k}")})
    reqs = []
    for k, r in enumerate(study.get("requirements") or []):
        reqs.append({"name": r.get("name", f"requirement {k}"), "expr": prov.rewrite(r["expr"], f"requirement {k}"),
                     "text": r["expr"]})
    # the System's fn returns extras after the algebraic values and derivatives, as motion's always did
    for a in applies:
        if a.kind != "prescribe":
            continue
        for tname in _TABLE_RE.findall(a.label):
            j = tables.get(tname, {}).get("jumps")
            if j and j.get("at"):
                a.to["jumps"] = sorted(set(a.to.get("jumps", []) + list(j["at"])))
                sysm.warnings.append(
                    f"{a.label}: table {tname!r} has {j['kind']} jumps at t = {', '.join(f'{x:g}' for x in j['at'])} s "
                    f"({tables[tname]['interp']} interpolation); the drive {a.to['name']!r} meets an impulse there and "
                    "its peak at those times is the table's, not the mechanism's. For a smooth path use "
                    "\"interp\": \"minjerk\" (rest at every keyframe) or \"pchip\"")
    _, changes = migrate_study(study, seats)
    warns = list(sysm.warnings) + [
        f"seat {old!r} is the old id form (moving/other, which changes when the grounding does); its stable id is "
        f"{new!r}{' with the opposite sign' if flip else ''}. motion.study_validate returns this study rewritten"
        for old, new, flip in changes]
    return Compiled(sysm.y_names, sysm.y0, sysm.y_units, sysm.alg_names, sysm.alg_units, list(sysm.inputs), sysm.fn,
                    applies, reactors, reqs, list(study.get("checks") or ["units", "energy_balance"]), t_end, dt,
                    study.get("couple"), sysm.values, warns, mets, sysm.symtab, _free(study, instances), controls, grid, time_notes,
                    tables)


def migrate_study(study: dict, seats: dict[str, dict]) -> tuple[dict, list[tuple[str, str, bool]]]:
    """The study with old seat ids ("moving/other") replaced by the stable ones ("a~b"). Where the
    stable frame runs the other way, angle/omega/pos/vel read negated and a torque or force applied
    there is negated, so the rewritten study computes exactly what the old one did.
    Returns (study, [(old, new, sign_flipped)])."""
    import copy
    aliases = {sid: s for sid, s in seats.items() if s.get("alias_of")}
    if not aliases:
        return study, []
    used: dict[str, tuple[str, bool]] = {}

    def fix(text: str) -> str:
        def sub(m):
            fn, sid = m.group(1), m.group(2)
            al = aliases.get(sid)
            if al is None:
                return m.group(0)
            flip = float(al.get("alias_sign", 1.0)) < 0
            used[sid] = (al["alias_of"], flip)
            new = f"{fn}({al['alias_of']})"
            return f"(-{new})" if flip and fn != "reaction" else new
        return _SEAT_RE.sub(sub, text)

    st = copy.deepcopy(study)
    for eq in st.get("equations") or []:
        if isinstance(eq.get("expr"), str):
            eq["expr"] = fix(eq["expr"])
    for a in st.get("apply") or []:
        for k in ("torque", "force", "friction", "input"):
            if isinstance(a.get(k), str):
                a[k] = fix(a[k])
        al = aliases.get(a.get("on")) if isinstance(a.get("on"), str) else None
        if al is not None:
            flip = float(al.get("alias_sign", 1.0)) < 0
            used[a["on"]] = (al["alias_of"], flip)
            a["on"] = al["alias_of"]
            for k in ("torque", "force"):
                if flip and isinstance(a.get(k), str):
                    a[k] = f"-({a[k]})"
    for key in ("requirements", "metrics"):
        for i, r in enumerate(st.get(key) or []):
            if isinstance(r, str):
                st[key][i] = fix(r)
            elif isinstance(r.get("expr"), str):
                r["expr"] = fix(r["expr"])
    for r in st.get("reactors") or []:
        for k in ("volume", "heat_loss"):
            if isinstance(r.get(k), str):
                r[k] = fix(r[k])
    return st, [(old, new, flip) for old, (new, flip) in used.items()]


DEFAULT_DT = 1e-3  # motion's physics step when a time block names neither steps nor dt


def time_grid(tb: dict, params: dict, notes: list | None = None) -> list[tuple[float, float]]:
    """A study's time block -> [(t_end_i, dt_i)], parsed by anvil-lang (CONTRACT 35; the grammar and
    its error text are shared with the engine). Motion's own decisions on top: no time block means
    5 s; a block or segment that names neither steps nor dt steps at 1 ms (as it always did; the shared
    default of 100 steps per block would refuse any end over 1 s), rounded down so the steps divide the
    span, and the run notes say so; each step must suit physics (10 us .. 10 ms, compile_study)."""
    import math as _m
    if not tb:
        if notes is not None:
            notes.append("time: 5 s at a 1 ms step, the motion default (the study has no time block)")
        return [(5.0, DEFAULT_DT)]
    from anvil_lang.timegrid import time_grid as shared
    grid = [(float(a), float(b)) for a, b in shared(tb, params)]
    blocks = tb["segments"] if "segments" in tb else [tb]
    out, t0 = [], 0.0
    for (t_e, dt_k), blk in zip(grid, blocks):
        if "steps" not in blk and "dt" not in blk:
            n = max(1, _m.ceil((t_e - t0) / DEFAULT_DT - 1e-9))
            dt_k = (t_e - t0) / n
            if notes is not None:
                notes.append(f"time: a {dt_k * 1e3:.4g} ms step{' up to ' + format(t_e, 'g') + ' s' if len(grid) > 1 else ''}, "
                             "the motion default (no steps or dt given)")
        out.append((t_e, dt_k))
        t0 = t_e
    return out


def _free(study: dict, instances: set[str]) -> list[str]:
    free = list(study.get("free") or [])
    bad = [i for i in free if i not in instances]
    if bad:
        raise E.StudyError(f"free: {', '.join(bad)} are not instances of the assembly", where="free")
    return free


def rk4(c: Compiled, t: float, y: list[float], u: list[float], h: float) -> list[float]:
    """Advance the study's own states with the mechanism inputs held for the step."""
    if not y:
        return y
    na, ny = len(c.alg_names), len(c.y_names)

    def f(tt, yy):
        return c.fn(tt, yy, u)[na:na + ny]

    k1 = f(t, y)
    k2 = f(t + h / 2, [a + h / 2 * b for a, b in zip(y, k1)])
    k3 = f(t + h / 2, [a + h / 2 * b for a, b in zip(y, k2)])
    k4 = f(t + h, [a + h * b for a, b in zip(y, k3)])
    return [a + h / 6 * (p + 2 * q + 2 * r + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4)]


def lhs_unit(text: str, symtab: dict) -> str:
    """SI unit of a requirement's left side: reductions over time keep their argument's unit,
    max_t/min_t are times. '' when dimensionless or not determinable."""
    side = re.split(r"(<=|>=|<|>)", text, maxsplit=1)[0]
    if re.search(r"\b(max_t|min_t)\(", side):
        return "s"
    side = re.sub(r"\b(final|max|min)\((?=[^(),]*(?:\([^()]*\)[^(),]*)*\))", "(", side)
    try:
        d = E.check(E.parse(side).lhs, symtab, "requirement").d
    except Exception:
        return ""
    base = {"[length]": "m", "[mass]": "kg", "[time]": "s", "[temperature]": "K", "[current]": "A",
            "[substance]": "mol"}
    num = [f"{base.get(k, k)}" + (f"^{v:g}" if v != 1 else "") for k, v in d.items() if v > 0]
    den = [f"{base.get(k, k)}" + (f"^{-v:g}" if v != -1 else "") for k, v in d.items() if v < 0]
    if not num and not den:
        return ""
    return "*".join(num or ["1"]) + ("/" + "/".join(den) if den else "")


def eval_metric(text: str, arrays: dict[str, Any]) -> float:
    """A section-36 expression over the run's series, reduced to one number (max, min, final, ...)."""
    ok, detail = eval_requirement(f"({text}) > -(10**300)", arrays)  # "1e300" would read as a symbol e300
    return float(detail.split(" > ")[0])


eval_requirement = system.eval_requirement  # moved to anvil-lang verbatim (step 2a)
