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
from anvil_lang import units as U

# ---------------------------------------------------------------- provider symbols

SEAT_FNS = {"angle": "rad", "omega": "rad/s", "pos": "m", "vel": "m/s", "reaction": "N"}
POINT_FNS = {"pos_x": "m", "pos_y": "m", "pos_z": "m", "vel_x": "m/s", "vel_y": "m/s", "vel_z": "m/s"}
PAIR_FNS = {"length": "m", "rate": "m/s"}
PIN_ATTRS = {"pulse": "s", "duty": "", "level": ""}
REACTOR_ATTRS = {"p": "Pa", "T": "K", "V": "m**3"}
PREFIX = "__mo"

_SEAT_RE = re.compile(r"\b(angle|omega|pos|vel|reaction)\(\s*([A-Za-z_][\w\-]*/[A-Za-z_][\w\-]*(?:#\d+)?)\s*\)")
_POINT = r"([A-Za-z_][\w\-]*)(?:@\[\s*([^\]]*)\])?"
_POINT_RE = re.compile(r"\b(pos_x|pos_y|pos_z|vel_x|vel_y|vel_z)\(\s*" + _POINT + r"\s*\)")
_PAIR_RE = re.compile(r"\b(length|rate)\(\s*" + _POINT + r"\s*,\s*" + _POINT + r"\s*\)")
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


@dataclass
class Input:
    """One per-step value read from the mechanism, the coupled firmware or a reactor."""
    name: str  # placeholder symbol
    kind: str  # seat | point | pair | pin | reactor
    fn: str
    args: tuple
    unit: str
    label: str  # as written, for series and messages


class Provider:
    def __init__(self, seats: dict[str, dict], instances: set[str], reactors: set[str]):
        self.seats = seats
        self.instances = instances
        self.reactors = reactors
        self.inputs: dict[str, Input] = {}
        self._by_key: dict[tuple, str] = {}

    def _slot(self, kind, fn, args, unit, label) -> str:
        key = (kind, fn, args)
        if key not in self._by_key:
            name = f"{PREFIX}{len(self._by_key)}"
            self._by_key[key] = name
            self.inputs[name] = Input(name, kind, fn, args, unit, label)
        return self._by_key[key]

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

        t = _SEAT_RE.sub(seat, text)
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

APPLY_KINDS = ("torque", "force", "friction", "input")
_MATH = {"Max": max, "Min": min, "Abs": abs, "sign": lambda x: (x > 0) - (x < 0)}


@dataclass
class ApplyEntry:
    kind: str  # torque | force | force_between | friction | input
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

    def series(self) -> list[dict]:
        out = [{"name": n, "unit": u} for n, u in zip(self.alg_names, self.alg_units)]
        out += [{"name": n, "unit": u} for n, u in zip(self.y_names, self.y_units)]
        out += [{"name": i.label, "unit": _pretty(i.unit)} for i in self.inputs]
        out += [{"name": a.label, "unit": {"torque": "N*m", "force": "N", "force_between": "N"}.get(a.kind, "")}
                for a in self.applies if a.kind in ("torque", "force", "force_between")]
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
    if study.get("kind", "motion") != "motion":
        raise E.StudyError(f"study {study.get('id')!r} is kind {study.get('kind')!r}, not motion")
    warnings: list[str] = []
    overrides = overrides or {}
    reactors = study.get("reactors", [])
    prov = Provider(seats, instances, {r["id"] for r in reactors})
    symtab: dict[str, E.Sym] = {"t": E.Sym("t", "coord", "s")}
    values: dict[str, float] = {}
    pparams: dict = {}

    # parameters, then constants (values in SI; units for the dimension check)
    for name, p in (study.get("parameters") or {}).items():
        v = overrides.get(name, p.get("value") if isinstance(p, dict) else p)
        if isinstance(p, dict) and "unit" in p and not isinstance(v, str):
            v = f"{v} {p['unit']}"
        q = _si_q(v, pparams, f"parameter {name}")
        pparams[name] = q
        values[name] = float(q.magnitude)
        symtab[name] = E.Sym(name, "parameter", _unit_str(q), value=values[name],
                             source=p.get("source") if isinstance(p, dict) else None)
    for c in study.get("constants") or []:
        name = c["name"]
        q = _si_q(overrides.get(name, c["value"]), pparams, f"constant {name}")
        pparams[name] = q
        values[name] = float(q.magnitude)
        if not c.get("source"):
            warnings.append(f"constant {name} has no source (section 4: every physical constant carries one)")
        symtab[name] = E.Sym(name, "constant", _unit_str(q), value=values[name], source=c.get("source"))

    qty = {q["name"]: q for q in study.get("quantities") or []}
    for n, q in qty.items():
        if q.get("kind", "scalar") != "scalar":
            raise E.NotSupported(f"quantity {n}: motion studies take scalar quantities", where=f"quantity {n}")
        symtab[n] = E.Sym(n, "scalar", str(U.quantity(f"1 {q.get('unit', '')}".strip()).to_base_units().units)
                          if q.get("unit") else "")

    def parse(text: str, where: str) -> E.Parsed:
        p = E.parse(prov.rewrite(text, where), where)
        for name, inp in prov.inputs.items():
            if name not in symtab:
                u = "" if not inp.unit else str(U.quantity(f"1 {inp.unit}").to_base_units().units)
                symtab[name] = E.Sym(name, "scalar", u if u != "dimensionless" else "")
        return p

    def dims(e, where):
        return E.check(e, symtab, where)

    # equations
    alg: dict[str, sp.Expr] = {}
    odes: dict[str, sp.Expr] = {}
    for eq in study.get("equations") or []:
        w = f"equation {eq.get('id')}"
        p = parse(eq["expr"], w)
        if p.rhs is None:
            raise E.StudyError(f"{w}: write it as 'name = expression' or 'dt(name) = expression'", where=w)
        lhs = p.lhs
        if isinstance(lhs, sp.Function) and type(lhs).__name__ == "dt" and isinstance(lhs.args[0], sp.Symbol):
            n = lhs.args[0].name
            target = odes
        elif isinstance(lhs, sp.Symbol):
            n = lhs.name
            target = alg
        else:
            raise E.NotSupported(f"{w}: the left side must be a quantity or dt(quantity), got {lhs}", where=w)
        if n not in qty:
            raise E.StudyError(f"{w}: {n!r} is not a declared quantity", where=w)
        if n in alg or n in odes:
            raise E.StudyError(f"{w}: {n} has two equations", where=w)
        dl, dr = dims(lhs, w), dims(p.rhs, w)
        if dl.d != dr.d:
            raise E.StudyError(f"{w}: left side is [{E.fmt_dim(dl.d)}] but right side is [{E.fmt_dim(dr.d)}]", where=w)
        target[n] = p.rhs
    missing = [n for n in qty if n not in alg and n not in odes]
    if missing:
        raise E.StudyError(f"quantities without an equation: {', '.join(missing)}")

    # Order algebraic equations by dependency (states and inputs are known each step).
    order: list[str] = []
    temp: set[str] = set()

    def visit(n: str, chain: list[str]):
        if n in order:
            return
        if n in temp:
            raise E.NotSupported("algebraic loop: " + " -> ".join(chain + [n]) +
                                 "; make one of them a state (dt(...)) or solve it by hand", where=f"equation for {n}")
        temp.add(n)
        for s in alg[n].free_symbols:
            if s.name in alg:
                visit(s.name, chain + [n])
        temp.discard(n)
        order.append(n)

    for n in alg:
        visit(n, [])

    # apply entries
    applies: list[ApplyEntry] = []
    app_exprs: list[sp.Expr] = []
    want = {"torque": "N*m", "force": "N"}
    for k, a in enumerate(study.get("apply") or []):
        w = f"apply[{k}]"
        kind = next((x for x in APPLY_KINDS if x in a), None)
        if kind is None:
            raise E.StudyError(f"{w}: needs one of {', '.join(APPLY_KINDS)}", where=w)
        p = parse(str(a[kind]), w)
        e = p.lhs if p.rhs is None else None
        if e is None:
            raise E.StudyError(f"{w}: an apply value is an expression, not an equation", where=w)
        d = dims(e, w)
        entry = ApplyEntry(kind, len(app_exprs), label=f"{kind}: {a[kind]}")
        if kind == "input":
            entry.to = a.get("to")
            if not entry.to or "part" not in entry.to or "control" not in entry.to:
                raise E.StudyError(f"{w}: input needs to: {{part, control}}", where=w)
        elif "between" in a:
            if kind != "force":
                raise E.StudyError(f"{w}: 'between' takes a force", where=w)
            pts = []
            for s in a["between"]:
                m = re.fullmatch(_POINT, s.strip())
                if not m:
                    raise E.StudyError(f"{w}: {s!r} is not instance or instance@[x,y,z]", where=w)
                pts.append(_pt(prov._inst(m.group(1), w), m.group(2)))
            entry.kind, entry.between = "force_between", tuple(pts)
        else:
            sid = a.get("on")
            if sid not in seats:
                raise E.StudyError(f"{w}: on = {sid!r} is not a seat; seats: {', '.join(sorted(seats)) or 'none'}", where=w)
            sk = seats[sid]["kind"]
            entry.on = sid
            if kind == "friction":
                kind_dim = "N*m" if sk in ("hinge", "ball") else "N"
                if sk == "cylindrical" and d.d == U.dim("N*m"):
                    kind_dim = "N*m"  # rotation; newtons go to the slide
                entry.to = {"dof": "rot" if kind_dim == "N*m" else "trans"}
            elif kind == "torque":
                if sk not in ("hinge", "cylindrical"):
                    raise E.StudyError(f"{w}: a torque needs a hinge or cylindrical seat; {sid} is {sk}", where=w)
                kind_dim = "N*m"
            else:
                if sk not in ("slider", "cylindrical"):
                    raise E.StudyError(f"{w}: a force on a seat needs a slider or cylindrical seat; {sid} is {sk}. "
                                       "For a force between two points use 'between'", where=w)
                kind_dim = "N"
            if d.d != U.dim(kind_dim):
                raise E.StudyError(f"{w}: a {kind} on a {sk} seat is [{E.fmt_dim(U.dim(kind_dim))}], "
                                   f"got [{E.fmt_dim(d.d)}]", where=w)
        if kind in want and entry.kind == "force_between" and d.d != U.dim("N"):
            raise E.StudyError(f"{w}: force is [{E.fmt_dim(d.d)}], expected newtons", where=w)
        applies.append(entry)
        app_exprs.append(e)

    for r in reactors:
        for key, unit in (("volume", "m**3"), ("heat_loss", "W")):
            if key not in r:
                if key == "volume":
                    raise E.StudyError(f"reactor {r.get('id')}: needs volume (an expression in m^3)", where=f"reactor {r.get('id')}")
                continue
            w = f"reactor {r['id']}.{key}"
            p = parse(str(r[key]), w)
            if p.rhs is not None:
                raise E.StudyError(f"{w}: an expression, not an equation", where=w)
            d = dims(p.lhs, w)
            if d.d != U.dim(unit):
                raise E.StudyError(f"{w}: expected [{E.fmt_dim(U.dim(unit))}], got [{E.fmt_dim(d.d)}]", where=w)
            applies.append(ApplyEntry(f"reactor_{key}", len(app_exprs), on=r["id"], label=w))
            app_exprs.append(p.lhs)

    y_names = list(odes)
    y0, y_units = [], []
    for n in y_names:
        init = qty[n].get("initial")
        if init is None:
            raise E.StudyError(f"quantity {n} is a state (dt({n}) = ...) and needs an initial value", where=f"quantity {n}")
        q = _si_q(init, pparams, f"quantity {n}.initial")
        if q.dimensionality != symtab[n].dim:
            raise E.StudyError(f"quantity {n}: initial value is [{E.fmt_dim(q.dimensionality)}] but the quantity is "
                               f"[{E.fmt_dim(symtab[n].dim)}]", where=f"quantity {n}")
        y0.append(float(q.magnitude))
        y_units.append(qty[n].get("unit", ""))

    # One function: substitute constants, then the algebraic chain, CSE'd and lambdified with math.
    T = sp.Symbol("t")
    ys = [sp.Symbol(n) for n in y_names]
    inputs = list(prov.inputs.values())
    us = [sp.Symbol(i.name) for i in inputs]
    const = {sp.Symbol(k): sp.Float(v) for k, v in values.items()}
    outs = [alg[n].xreplace(const) for n in order]
    rep = {}
    for n, e in zip(order, outs):
        rep[sp.Symbol(n)] = e.xreplace(rep)
    alg_e = [rep[sp.Symbol(n)] for n in order]
    ode_e = [odes[n].xreplace(const).xreplace(rep) for n in y_names]
    app_e = [e.xreplace(const).xreplace(rep) for e in app_exprs]
    allx = alg_e + ode_e + app_e
    left = set().union(*[e.free_symbols for e in allx]) if allx else set()
    unknown = sorted(s.name for s in left if s not in set(ys) | set(us) | {T})
    if unknown:
        raise E.StudyError("symbols resolve nowhere: " + ", ".join(unknown) +
                           " (not a quantity, parameter, constant or motion symbol)")
    fn = sp.lambdify([T, ys, us], allx, modules=[_MATH, "math"], cse=True)

    tb = study.get("time") or {}
    t_end = float(_si_q(tb.get("end", "5 s"), pparams, "time.end").magnitude)
    dt = float(_si_q(tb.get("dt", "1 ms"), pparams, "time.dt").magnitude)
    if not (1e-5 <= dt <= 0.01):
        raise E.StudyError(f"time.dt = {dt} s; use 10 us .. 10 ms", where="time")
    mets = []
    for k, mt in enumerate(study.get("metrics") or []):
        mets.append({"name": mt if isinstance(mt, str) else mt.get("name", mt["expr"]),
                     "expr": prov.rewrite(mt if isinstance(mt, str) else mt["expr"], f"metric {k}")})
    reqs = []
    for k, r in enumerate(study.get("requirements") or []):
        reqs.append({"name": r.get("name", f"requirement {k}"), "expr": prov.rewrite(r["expr"], f"requirement {k}"),
                     "text": r["expr"]})
    return Compiled(y_names, y0, y_units, order, [qty[n].get("unit", "") for n in order], inputs, fn, applies,
                    reactors, reqs, list(study.get("checks") or ["units", "energy_balance"]), t_end, dt,
                    study.get("couple"), values, warnings, mets, symtab)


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


def eval_requirement(text: str, arrays: dict[str, Any]) -> tuple[bool, str]:
    """Section 36 semantics: single-argument max()/min() range over every saved step.

    `text` is the provider-rewritten requirement; `arrays` maps symbol names (quantities,
    placeholders, parameters) to per-step arrays or scalars. Parsed with sympy, never eval'd.
    """
    import numpy as np
    from sympy.parsing.sympy_parser import parse_expr, standard_transformations
    t = re.sub(r"\b(max|min)\((?=[^(),]*(?:\([^()]*\)[^(),]*)*\))", lambda m: f"t{m.group(1)}_(", text)
    m = re.split(r"(<=|>=|<|>)", t, maxsplit=1)
    if len(m) != 3:
        raise E.StudyError(f"requirement {text!r}: needs a comparison (<, <=, >, >=)")
    lhs, op, rhs = m
    fns = {"tmax_": sp.Function("tmax_"), "tmin_": sp.Function("tmin_"), "final": sp.Function("final"),
           "max_t": sp.Function("tmax_"), "min_t": sp.Function("tmin_"), "abs": sp.Abs, "sqrt": sp.sqrt,
           "exp": sp.exp, "pi": sp.pi, "max": sp.Max, "min": sp.Min}
    mods = [{"tmax_": np.max, "tmin_": np.min, "final": lambda x: np.asarray(x)[-1] if np.ndim(x) else x, "Max": np.maximum, "Min": np.minimum}, "numpy"]
    vals = []
    for side in (lhs, rhs):
        idents = set(re.findall(r"[A-Za-z_]\w*", side)) - set(fns)
        missing = sorted(i for i in idents if i not in arrays)
        if missing:
            raise E.StudyError(f"requirement {text!r}: unknown symbols {', '.join(missing)}")
        e = parse_expr(side, local_dict={**fns, **{i: sp.Symbol(i) for i in idents}},
                       transformations=standard_transformations)
        args = sorted(idents)
        f = sp.lambdify([sp.Symbol(i) for i in args], e, modules=mods)
        v = np.asarray(f(*[np.asarray(arrays[i], float) for i in args]), float)
        if v.ndim:
            raise E.StudyError(f"requirement {text!r}: {side.strip()} is a time series; wrap it in max() or min()")
        vals.append(float(v))
    a, b = vals
    ok = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[op]
    return ok, f"{a:.6g} {op} {b:.6g}: {'pass' if ok else 'fail'}"
