"""
semantic_normalizer.py  --  Phase 2: Semantic Normalization for the Tracing Tool
==================================================================================

Takes the Phase 1 AST of a REFERENCE C file and a STUDENT C file and works out
which parts correspond, without touching the student's code:

  * function correspondences   (by name, else by signature and structure)
  * variable correspondences   (e.g. student `sum` <-> reference `total`),
                               matched by what each variable DOES, not by its
                               name or declaration order
  * equivalent operations      (e.g. a `while` loop <-> a `for` loop,
                               `x = x + 1` <-> `x += 1` <-> `x++`,
                               `a > b` <-> `b < a`)

Every match carries a confidence score and the evidence used, and every
structure keeps its location in the ORIGINAL student file.

Usage (command line):
    python semantic_normalizer.py ref.c stu.c                  # JSON to stdout
    python semantic_normalizer.py ref.c stu.c -o normalization.json

Usage (from Python):
    from semantic_normalizer import normalize_files, tracer_role_mapping
    norm = normalize_files("ref.c", "stu.c")
    role_mapping = tracer_role_mapping(norm)   # same format mainc.py uses
"""

import argparse
import json
import re
import sys

import ast_extractor

SCHEMA_VERSION = "1.1"

_C_WORDS = {
    "int", "float", "double", "char", "long", "short", "unsigned", "signed",
    "void", "const", "static", "struct", "union", "enum", "sizeof", "return",
    "if", "else", "for", "while", "do", "switch", "case", "break", "continue",
    "default", "typedef", "NULL", "true", "false", "bool",
}
_IDENT = re.compile(r"[A-Za-z_]\w*")
_NUM = re.compile(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+)([fFlLuU]*)(?![\w.])")
_SWAP_CMP = {">": "<", ">=": "<="}


# --------------------------------------------------------------------------
# Expression helpers (text level; the AST gives us clean source text)
# --------------------------------------------------------------------------

def identifiers(text):
    """Variable-like names used in an expression."""
    if not text:
        return []
    # drop member names after . / -> so `p.x` only yields `p`
    text = re.sub(r"(\.|->)\s*[A-Za-z_]\w*", "", text)
    return [t for t in _IDENT.findall(text) if t not in _C_WORDS]


def _norm_number(m):
    num = m.group(1)
    if "." in num:
        val = float(num)
        return repr(val)          # 0.0f / 0.0 / 0. -> 0.0
    return str(int(num))


def _strip_outer_parens(s):
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        for i, ch in enumerate(s):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(s) - 1:
                return s          # first '(' closes early: not a wrapper
        s = s[1:-1].strip()
    return s


def _split_top(s, ops):
    """Split s at the LAST top-level occurrence of one of ops.
    Returns (left, op, right) or None."""
    depth = 0
    i = len(s) - 1
    while i >= 0:
        ch = s[i]
        if ch in ")]":
            depth += 1
        elif ch in "([":
            depth -= 1
        elif depth == 0:
            for op in sorted(ops, key=len, reverse=True):
                j = i - len(op) + 1
                if j > 0 and s[j:i + 1] == op:
                    before = s[j - 1]
                    after = s[i + 1] if i + 1 < len(s) else ""
                    # skip pieces of longer operators (<=, ==, ->, <<, ...)
                    if before in "<>=!-+*/&|" or after in "=<>":
                        continue
                    return s[:j].strip(), op, s[i + 1:].strip()
        i -= 1
    return None


def canonical_expr(text, rename=None):
    """Canonical text for an expression: renamed identifiers, normalised
    numbers and spacing, redundant outer parentheses removed, and
    `a > b` / `a >= b` rewritten as `b < a` / `b <= a`."""
    if text is None:
        return None
    rename = rename or {}
    s = _IDENT.sub(lambda m: rename.get(m.group(0), m.group(0)), text)
    s = _NUM.sub(_norm_number, s)
    s = re.sub(r"\s+", "", s)
    s = _strip_outer_parens(s)
    parts = _split_top(s, ["<=", ">=", "<", ">", "==", "!="])
    if parts and not _split_top(parts[0], ["&&", "||"]) and \
            not _split_top(parts[2], ["&&", "||"]):
        left, op, right = parts
        left, right = _strip_outer_parens(left), _strip_outer_parens(right)
        if op in _SWAP_CMP:
            left, op, right = right, _SWAP_CMP[op], left
        elif op in ("==", "!=") and right < left:
            left, right = right, left
        s = f"{left}{op}{right}"
    return s


def canonical_assignment(a, rename=None):
    """`x += e`, `x = x + e`, `x = e + x` -> 'x=x+(e)';  x++ / ++x / x += 1
    -> 'x=x+(1)'.  Returns (target, canonical_text)."""
    rename = rename or {}
    tgt = rename.get(a["target"], a["target"])
    op = a["operator"]
    if op in ("++", "--"):
        return tgt, f"{tgt}={tgt}{op[0]}(1)"
    val = canonical_expr(a.get("value"), rename)
    if op != "=" and op.endswith("="):
        return tgt, f"{tgt}={tgt}{op[:-1]}({_strip_outer_parens(val)})"
    # plain '=': fold x = x + e / x = e + x into the compound form
    parts = _split_top(val or "", ["+", "-", "*", "/"])
    if parts:
        left, bop, right = parts
        if _strip_outer_parens(left) == tgt:
            return tgt, f"{tgt}={tgt}{bop}({_strip_outer_parens(right)})"
        if bop in "+*" and _strip_outer_parens(right) == tgt:
            return tgt, f"{tgt}={tgt}{bop}({_strip_outer_parens(left)})"
    return tgt, f"{tgt}={val}"


def _line(loc):
    return loc["start_line"] if loc else None


# --------------------------------------------------------------------------
# Per-function analysis
# --------------------------------------------------------------------------

class FunctionInfo:
    """Derived facts about one function in one file."""

    def __init__(self, fn):
        self.fn = fn
        self.name = fn["name"]
        self.parent = {s["id"]: s.get("parent")
                       for s in fn["loops"] + fn["conditionals"]}
        self.vars = {v["name"]: v for v in fn["parameters"] + fn["locals"]}
        self.loops = sorted(fn["loops"], key=lambda s: _line(s["location"]))
        self.conds = sorted(fn["conditionals"],
                            key=lambda s: _line(s["location"]))
        self.loop_info = {l["id"]: self._loop_shape(l) for l in self.loops}
        self.features = {n: self._features(v) for n, v in self.vars.items()}

    # is structure `sid` inside structure `anc` (or equal to it)?
    def inside(self, sid, anc):
        while sid is not None:
            if sid == anc:
                return True
            sid = self.parent.get(sid)
        return False

    def in_any_loop(self, sid):
        while sid is not None:
            if sid.split(".")[-1].startswith("loop"):
                return True
            sid = self.parent.get(sid)
        return False

    def _loop_shape(self, loop):
        """Work out (variable, start, condition, step) for any loop kind, so
        `for (i = 0; i < n; i++)` and `i = 0; while (i < n) { ...; i++; }`
        come out the same."""
        lid = loop["id"]
        cond_vars = identifiers(loop.get("condition"))
        var, start, step = None, None, None
        if loop["kind"] == "for" and loop["loop_variables"]:
            var = loop["loop_variables"][0]
            init = loop.get("init") or ""
            if "=" in init:
                start = init.split("=", 1)[1].strip()
            inc = [a for a in self.fn["assignments"]
                   if a["enclosing"] == lid and a["target"] == var]
            if inc:
                step = inc[0]
        else:
            # loop variable: in the condition AND updated directly in the body
            for a in self.fn["assignments"]:
                if a["enclosing"] == lid and a["target"] in cond_vars:
                    var, step = a["target"], a
            if var is not None:
                loop_line = _line(loop["location"])
                before = [a for a in self.fn["assignments"]
                          if a["target"] == var and a["operator"] == "=" and
                          _line(a["location"]) < loop_line]
                if before:
                    start = before[-1].get("value")
                elif var in self.vars and self.vars[var].get("initializer"):
                    start = self.vars[var]["initializer"]
        return {"var": var, "start": start, "step": step,
                "condition": loop.get("condition")}

    def _features(self, v):
        name = v["name"]
        tags = set()
        if v["scope"] == "parameter":
            tags.add(f"param{self.fn['parameters'].index(v)}")
        tags.add(f"type:{v['type_category']}")
        if v.get("initializer") is not None:
            lit = canonical_expr(v["initializer"])
            if _NUM.fullmatch(v["initializer"].strip()) or \
                    re.fullmatch(r"-?[\d.]+", lit or ""):
                tags.add(f"init:{lit}")
            else:
                tags.add("init:expr")
            if re.search(r"[A-Za-z_]\w*\s*\(", v["initializer"]):
                tags.add("from_call")
        for lid, shape in self.loop_info.items():
            if shape["var"] == name:
                tags.add("loop_counter")
            elif name in identifiers(shape["condition"]):
                tags.add("loop_bound")
        for c in self.fn["conditionals"]:
            if name in identifiers(c.get("condition")):
                tags.add("in_condition")
        for r in self.fn["returns"]:
            if name in identifiers(r.get("value")):
                tags.add("returned")
        for call in self.fn["calls"]:
            for arg in call.get("arguments", call.get("args", [])) or []:
                if name in identifiers(arg if isinstance(arg, str)
                                       else str(arg)):
                    tags.add("call_arg")
        deps = set(identifiers(v.get("initializer")))
        writes = 0
        for a in self.fn["assignments"]:
            if a["target"] != name:
                continue
            writes += 1
            deps.update(identifiers(a.get("value")))
            if "loop_counter" in tags:
                continue
            in_loop = self.in_any_loop(a["enclosing"])
            _, canon = canonical_assignment(a)
            if in_loop and re.fullmatch(rf"{re.escape(name)}=" +
                                        rf"{re.escape(name)}[+-]\(1\)", canon):
                tags.add("counter")
            elif in_loop and canon.startswith(f"{name}={name}"):
                tags.add("accumulator")
            elif not in_loop and a["operator"] == "=":
                tags.add("derived")
        if writes == 0 and v.get("initializer") and \
                identifiers(v["initializer"]):
            tags.add("derived")
        # used as an array index / indexed as an array
        for text in self._all_texts():
            if re.search(rf"\[[^\]]*\b{re.escape(name)}\b[^\]]*\]", text):
                tags.add("index")
            if re.search(rf"\b{re.escape(name)}\s*\[", text):
                tags.add("indexed")
        deps.discard(name)
        return {"tags": tags, "deps": deps, "scope": v["scope"],
                "type": v["type_category"],
                "order": list(self.vars).index(name),
                "line": _line(v["location"])}

    def _all_texts(self):
        if not hasattr(self, "_texts"):
            t = [a.get("text") or "" for a in self.fn["assignments"]]
            t += [c.get("condition") or "" for c in self.fn["conditionals"]]
            t += [l.get("condition") or "" for l in self.fn["loops"]]
            t += [r.get("value") or "" for r in self.fn["returns"]]
            t += [v.get("initializer") or "" for v in self.vars.values()]
            self._texts = t
        return self._texts


# --------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------

_NUMERIC = {"int", "float", "double", "char", "long", "short", "unsigned"}
_MAX_VAR_SCORE = 16.0


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def _var_score(sf, rf, mapping, n_s, n_r):
    """How alike a student variable and a reference variable are."""
    score, why = 0.0, []
    if sf["type"] == rf["type"]:
        score += 3
        why.append(f"same type ({sf['type']})")
    elif sf["type"] in _NUMERIC and rf["type"] in _NUMERIC:
        score += 1
        why.append("both numeric")
    else:
        score -= 3
    if sf["scope"] == rf["scope"]:
        score += 1
    s_roles = {t for t in sf["tags"] if not t.startswith("type:")}
    r_roles = {t for t in rf["tags"] if not t.startswith("type:")}
    j = _jaccard(s_roles, r_roles)
    score += 7 * j
    shared = sorted(s_roles & r_roles)
    if shared:
        why.append("same role: " + ", ".join(shared))
    if sf["deps"] or rf["deps"]:
        mapped = {mapping.get(d, d) for d in sf["deps"]}
        dj = _jaccard(mapped, rf["deps"])
        score += 3 * dj
        if dj > 0 and mapping:
            why.append("computed from the matching variables")
    else:
        score += 1.5
    # small tie-breaker: similar declaration position
    score += 1 - abs(sf["order"] / max(n_s, 1) - rf["order"] / max(n_r, 1))
    return score, why


def match_variables(sfi, rfi, threshold=6.0):
    """Greedy one-to-one variable matching, refined once with data flow."""
    mapping = {}
    result = []
    for _round in range(3):
        pairs = []
        for sn, sf in sfi.features.items():
            for rn, rf in rfi.features.items():
                sc, why = _var_score(sf, rf, mapping, len(sfi.features),
                                     len(rfi.features))
                if sn == rn:
                    sc += 0.5      # same name: weak hint only
                pairs.append((sc, sn, rn, why))
        pairs.sort(key=lambda p: (-p[0], p[1], p[2]))
        used_s, used_r, new_map, result = set(), set(), {}, []
        for sc, sn, rn, why in pairs:
            if sc < threshold or sn in used_s or rn in used_r:
                continue
            used_s.add(sn)
            used_r.add(rn)
            new_map[sn] = rn
            result.append({
                "student": sn, "reference": rn,
                "renamed": sn != rn,
                "confidence": round(min(sc / _MAX_VAR_SCORE, 1.0), 2),
                "evidence": why,
                "student_line": sfi.features[sn]["line"],
                "reference_line": rfi.features[rn]["line"],
            })
        if new_map == mapping:
            break
        mapping = new_map
    unmatched_s = sorted(set(sfi.features) - set(mapping))
    unmatched_r = sorted(set(rfi.features) - set(mapping.values()))
    result.sort(key=lambda r: r["student_line"] or 0)
    return mapping, result, unmatched_s, unmatched_r


def _fn_score(s, r):
    sc = 0.0
    sp = [p["type_category"] for p in s["parameters"]]
    rp = [p["type_category"] for p in r["parameters"]]
    sc += 3 if sp == rp else (1 if len(sp) == len(rp) else 0)
    sc += 2 if s["return_type_category"] == r["return_type_category"] else 0
    for k in ("loops", "conditionals", "returns"):
        sc += 1 if len(s[k]) == len(r[k]) else 0
    return sc


def match_functions(stu, ref):
    """Same name first; renamed helpers by signature and shape."""
    s_fns = {f["name"]: f for f in stu["functions"] if f["is_definition"]}
    r_fns = {f["name"]: f for f in ref["functions"] if f["is_definition"]}
    out, used = [], set()
    for n in s_fns:
        if n in r_fns:
            out.append({"student": n, "reference": n, "confidence": 1.0,
                        "evidence": ["same name"]})
            used.add(n)
    rest_s = [n for n in s_fns if n not in used]
    rest_r = [n for n in r_fns if n not in used]
    pairs = sorted(((_fn_score(s_fns[a], r_fns[b]), a, b)
                    for a in rest_s for b in rest_r), reverse=True)
    us, ur = set(), set()
    for sc, a, b in pairs:
        if sc >= 5 and a not in us and b not in ur:
            us.add(a)
            ur.add(b)
            out.append({"student": a, "reference": b,
                        "confidence": round(sc / 10, 2),
                        "evidence": ["same parameter/return types and shape"]})
    return out, s_fns, r_fns


def _loop_canon(fi, lid, rename):
    sh = fi.loop_info[lid]
    var = rename.get(sh["var"], sh["var"]) if sh["var"] else None
    step = canonical_assignment(sh["step"], rename)[1] if sh["step"] else None
    return {
        "variable": var,
        "start": canonical_expr(sh["start"], rename),
        "condition": canonical_expr(sh["condition"], rename),
        "step": step,
    }


def _pair_in_order(s_items, r_items, sim):
    """Pair structures: best similarity first, ties broken by position."""
    pairs = sorted(((sim(a, b), i, j) for i, a in enumerate(s_items)
                    for j, b in enumerate(r_items)),
                   key=lambda p: (-p[0], abs(p[1] - p[2]), p[1]))
    us, ur, out = set(), set(), []
    for sc, i, j in pairs:
        if sc > 0 and i not in us and j not in ur:
            us.add(i)
            ur.add(j)
            out.append((s_items[i], r_items[j]))
    out.sort(key=lambda p: _line(p[0]["location"]))
    return out, [s for k, s in enumerate(s_items) if k not in us], \
        [r for k, r in enumerate(r_items) if k not in ur]


def _step_line(fi, lid):
    step = fi.loop_info[lid]["step"]
    return _line(step["location"]) if step else None


def _loop_var_lines(fi, lid):
    """Lines that set up or step a loop's variable: its declaration, a plain
    `i = 0` before the loop, and the step (`i++`, `i += 1`, ...)."""
    sh = fi.loop_info[lid]
    var = sh["var"]
    if var is None:
        return []
    loop_line = _line(next(l for l in fi.loops if l["id"] == lid)["location"])
    lines = set()
    if var in fi.vars:
        lines.add(_line(fi.vars[var]["location"]))
    for a in fi.fn["assignments"]:
        if a["target"] == var and a["operator"] == "=" and \
                _line(a["location"]) < loop_line:
            lines.add(_line(a["location"]))
    if sh["step"]:
        lines.add(_line(sh["step"]["location"]))
    lines.discard(None)
    return sorted(lines)


def match_structures(sfi, rfi, vmap, fn_rename=None):
    """Loops, conditionals, assignments and initial values that do the
    same job."""
    vmap = {**(fn_rename or {}), **vmap}
    # ---- loops --------------------------------------------------------
    s_can = {l["id"]: _loop_canon(sfi, l["id"], vmap) for l in sfi.loops}
    r_can = {l["id"]: _loop_canon(rfi, l["id"], {}) for l in rfi.loops}

    def loop_sim(a, b):
        ca, cb = s_can[a["id"]], r_can[b["id"]]
        return 1 + sum(ca[k] == cb[k] and ca[k] is not None
                       for k in ("variable", "start", "condition", "step"))

    lpairs, lu_s, lu_r = _pair_in_order(sfi.loops, rfi.loops, loop_sim)
    smap = {}
    loops = []
    for a, b in lpairs:
        smap[a["id"]] = b["id"]
        ca, cb = s_can[a["id"]], r_can[b["id"]]
        same = all(ca[k] == cb[k] for k in ca)
        note = None
        if a["kind"] != b["kind"]:
            note = (f"student uses a {a['kind']} loop, reference uses a "
                    f"{b['kind']} loop")
            if "do_while" in (a["kind"], b["kind"]):
                note += " (a do-while always runs at least once)"
        loops.append({
            "student_id": a["id"], "reference_id": b["id"],
            "student_kind": a["kind"], "reference_kind": b["kind"],
            "equivalent": same and "do_while" not in
            {a["kind"], b["kind"]} - ({a["kind"]} & {b["kind"]}),
            "differences": [k for k in ca if ca[k] != cb[k]],
            "student_canonical": ca, "reference_canonical": cb,
            "student_line": _line(a["location"]),
            "reference_line": _line(b["location"]),
            # where the loop variable is stepped (for a `for` loop this is the
            # header line); needed to line up traces of while vs for loops
            "student_step_line": _step_line(sfi, a["id"]),
            "reference_step_line": _step_line(rfi, b["id"]),
            # the loop variable and the lines where it is set up / stepped
            "student_variable": sfi.loop_info[a["id"]]["var"],
            "reference_variable": rfi.loop_info[b["id"]]["var"],
            "student_var_lines": _loop_var_lines(sfi, a["id"]),
            "reference_var_lines": _loop_var_lines(rfi, b["id"]),
            "note": note,
        })

    # ---- conditionals ---------------------------------------------------
    def cond_sim(a, b):
        sc = 1
        if canonical_expr(a.get("condition"), vmap) == \
                canonical_expr(b.get("condition")):
            sc += 3
        if smap.get(a.get("parent"), a.get("parent")) == b.get("parent"):
            sc += 2
        if a["kind"] == b["kind"]:
            sc += 1
        return sc

    cpairs, cu_s, cu_r = _pair_in_order(sfi.conds, rfi.conds, cond_sim)
    conds = []
    for a, b in cpairs:
        smap[a["id"]] = b["id"]
        ca = canonical_expr(a.get("condition"), vmap)
        cb = canonical_expr(b.get("condition"))
        conds.append({
            "student_id": a["id"], "reference_id": b["id"],
            "kind": a["kind"] if a["kind"] == b["kind"]
            else f"{a['kind']} vs {b['kind']}",
            "equivalent": ca == cb and a.get("has_else") == b.get("has_else"),
            "student_condition": a.get("condition"),
            "reference_condition": b.get("condition"),
            "student_canonical": ca, "reference_canonical": cb,
            "student_line": _line(a["location"]),
            "reference_line": _line(b["location"]),
        })

    # ---- assignments (skip loop steps: already covered by the loop) ---
    loop_steps_s = {id(sfi.loop_info[l]["step"]) for l in sfi.loop_info}
    loop_steps_r = {id(rfi.loop_info[l]["step"]) for l in rfi.loop_info}
    s_as = [a for a in sfi.fn["assignments"] if id(a) not in loop_steps_s]
    r_as = [a for a in rfi.fn["assignments"] if id(a) not in loop_steps_r]

    def asg_sim(a, b):
        ta, ca = canonical_assignment(a, vmap)
        tb, cb = canonical_assignment(b)
        if ta != tb:
            return 0
        sc = 2
        if smap.get(a["enclosing"], a["enclosing"]) == b["enclosing"]:
            sc += 2
        if ca == cb:
            sc += 3
        return sc

    apairs, au_s, au_r = _pair_in_order(s_as, r_as, asg_sim)
    asgs = []
    for a, b in apairs:
        ca = canonical_assignment(a, vmap)[1]
        cb = canonical_assignment(b)[1]
        asgs.append({
            "student_text": a.get("text"), "reference_text": b.get("text"),
            "equivalent": ca == cb,
            "student_canonical": ca, "reference_canonical": cb,
            "student_line": _line(a["location"]),
            "reference_line": _line(b["location"]),
        })

    # ---- initial values of matched variables ---------------------------
    inits = []
    for sn, rn in vmap.items():
        sv, rv = sfi.vars.get(sn), rfi.vars.get(rn)
        if not sv or not rv or sv.get("loop") or rv.get("loop"):
            continue      # loop counters are compared as part of the loop
        si, ri = sv.get("initializer"), rv.get("initializer")
        if si is None and ri is None:
            continue
        ca, cb = canonical_expr(si, vmap), canonical_expr(ri)
        inits.append({
            "student_text": f"{sn} = {si}" if si is not None else sn,
            "reference_text": f"{rn} = {ri}" if ri is not None else rn,
            "equivalent": ca == cb,
            "student_canonical": ca, "reference_canonical": cb,
            "student_line": _line(sv["location"]),
            "reference_line": _line(rv["location"]),
        })
    inits.sort(key=lambda d: d["student_line"] or 0)

    # ---- returns: the value a function hands back ----------------------
    # `return ++x` and `return x++` give different values, so (unlike loop
    # steps) the text of the returned expression is compared.
    def _ret_text(r):
        return "return" + (f" {r['value']}" if r.get("value") is not None
                           else "")

    def _ret_canon(r, rename):
        v = r.get("value")
        return canonical_expr(v, rename) if v is not None else ""

    def ret_sim(a, b):
        sc = 1
        if _ret_canon(a, vmap) == _ret_canon(b, {}):
            sc += 3
        if smap.get(a.get("enclosing"), a.get("enclosing")) == \
                b.get("enclosing"):
            sc += 2
        return sc

    rpairs, ru_s, ru_r = _pair_in_order(sfi.fn["returns"], rfi.fn["returns"],
                                        ret_sim)
    rets = []
    for a, b in rpairs:
        ca, cb = _ret_canon(a, vmap), _ret_canon(b, {})
        rets.append({
            "student_text": _ret_text(a), "reference_text": _ret_text(b),
            "equivalent": ca == cb,
            "student_canonical": ca, "reference_canonical": cb,
            "student_line": _line(a["location"]),
            "reference_line": _line(b["location"]),
        })

    # ---- calls: a removed or changed call changes what the program does -
    def _call_text(c):
        return f"{c['callee']}({', '.join(c.get('arguments') or [])})"

    def _arg_canon(arg, rename):
        # string literals (e.g. printf formats) are compared exactly
        return arg if arg.startswith('"') else canonical_expr(arg, rename)

    def _call_canon(c, rename):
        callee = rename.get(c["callee"], c["callee"])
        args = ",".join(_arg_canon(x, rename) for x in c.get("arguments") or [])
        return f"{callee}({args})"

    def call_sim(a, b):
        if vmap.get(a["callee"], a["callee"]) != b["callee"]:
            return 0              # different function: never a pair
        sc = 1
        if _call_canon(a, vmap) == _call_canon(b, {}):
            sc += 3
        if smap.get(a.get("enclosing"), a.get("enclosing")) == \
                b.get("enclosing"):
            sc += 2
        return sc

    cl_pairs, cl_u_s, cl_u_r = _pair_in_order(sfi.fn["calls"], rfi.fn["calls"],
                                              call_sim)
    calls = []
    for a, b in cl_pairs:
        ca, cb = _call_canon(a, vmap), _call_canon(b, {})
        calls.append({
            "student_text": _call_text(a), "reference_text": _call_text(b),
            "equivalent": ca == cb,
            "student_canonical": ca, "reference_canonical": cb,
            "student_line": _line(a["location"]),
            "reference_line": _line(b["location"]),
        })

    # ---- anything left without a partner ---------------------------------
    def _ids(items, kind):
        out = []
        for s in items:
            if s.get("text"):
                text = s["text"]
            elif "callee" in s:
                text = _call_text(s)
            elif "value_type_category" in s:
                text = _ret_text(s)
            else:
                text = s.get("condition")
            out.append({"id": s.get("id"), "kind": kind, "text": text,
                        "line": _line(s["location"])})
        return out

    return {
        "loops": loops, "conditionals": conds, "assignments": asgs,
        "initializations": inits, "returns": rets, "calls": calls,
        "unmatched_student": (_ids(lu_s, "loop") + _ids(cu_s, "conditional")
                              + _ids(au_s, "assignment")
                              + _ids(ru_s, "return") + _ids(cl_u_s, "call")),
        "unmatched_reference": (_ids(lu_r, "loop") + _ids(cu_r, "conditional")
                                + _ids(au_r, "assignment")
                                + _ids(ru_r, "return")
                                + _ids(cl_u_r, "call")),
    }


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def normalize(ref_ast, stu_ast):
    """Build the Phase 2 correspondence document from two Phase 1 ASTs."""
    fmap, s_fns, r_fns = match_functions(stu_ast, ref_ast)
    for m in fmap:       # where each matched function starts (for trace lines)
        m["student_line"] = _line(s_fns[m["student"]]["location"])
        m["reference_line"] = _line(r_fns[m["reference"]]["location"])
    variables, structures, unmatched = {}, {}, {}
    for m in fmap:
        sfi = FunctionInfo(s_fns[m["student"]])
        rfi = FunctionInfo(r_fns[m["reference"]])
        vmap, vlist, us, ur = match_variables(sfi, rfi)
        variables[m["student"]] = vlist
        unmatched[m["student"]] = {"student": us, "reference": ur}
        fn_rename = {f["student"]: f["reference"] for f in fmap}
        structures[m["student"]] = match_structures(sfi, rfi, vmap,
                                                    fn_rename)

    # Functions with no partner (a helper the student removed or added).
    done_s = {m["student"] for m in fmap}
    done_r = {m["reference"] for m in fmap}
    unmatched_functions = {
        "student": sorted(n for n in s_fns if n not in done_s),
        "reference": sorted(n for n in r_fns if n not in done_r),
    }

    differences = []
    for fn, st in structures.items():
        for kind in ("loops", "conditionals", "assignments",
                     "initializations", "returns", "calls"):
            for p in st[kind]:
                if not p["equivalent"]:
                    differences.append({
                        "function": fn, "kind": kind.rstrip("s"),
                        "status": "different",
                        "student_line": p["student_line"],
                        "reference_line": p["reference_line"],
                        "student": p.get("student_text") or
                        p.get("student_condition") or p.get("student_kind"),
                        "reference": p.get("reference_text") or
                        p.get("reference_condition") or
                        p.get("reference_kind"),
                    })
        # operations that exist on one side only: removed / added statements
        for u in st["unmatched_reference"]:
            differences.append({
                "function": fn, "kind": u["kind"],
                "status": "missing_in_student",
                "student_line": None, "reference_line": u["line"],
                "student": None, "reference": u["text"]})
        for u in st["unmatched_student"]:
            differences.append({
                "function": fn, "kind": u["kind"],
                "status": "extra_in_student",
                "student_line": u["line"], "reference_line": None,
                "student": u["text"], "reference": None})
    for name in unmatched_functions["reference"]:
        differences.append({
            "function": name, "kind": "function",
            "status": "missing_in_student",
            "student_line": None, "reference_line": _line(r_fns[name]["location"]),
            "student": None, "reference": f"function {name}"})
    for name in unmatched_functions["student"]:
        differences.append({
            "function": name, "kind": "function",
            "status": "extra_in_student",
            "student_line": _line(s_fns[name]["location"]), "reference_line": None,
            "student": f"function {name}", "reference": None})
    differences.sort(key=lambda d: (d["student_line"] or d["reference_line"]
                                    or 0))
    return {
        "schema_version": SCHEMA_VERSION,
        "reference_file": ref_ast["file"],
        "student_file": stu_ast["file"],
        "parse_ok": ref_ast["parse_ok"] and stu_ast["parse_ok"],
        "functions": fmap,
        "unmatched_functions": unmatched_functions,
        "variables": variables,
        "unmatched_variables": unmatched,
        "structures": structures,
        "differences": differences,
    }


def normalize_files(ref_path, stu_path, out_path=None):
    ref_ast = ast_extractor.extract_ast(ref_path)
    stu_ast = ast_extractor.extract_ast(stu_path)
    norm = normalize(ref_ast, stu_ast)
    if out_path:
        with open(out_path, "w") as f:
            json.dump(norm, f, indent=2)
    return norm


def tracer_line_map(norm, min_confidence=0.5):
    """Line correspondences for aligning trace logs:
    {student_line: reference_line}, built from the matched functions,
    variables, loops (including the line where the loop variable is stepped),
    conditionals, assignments, initial values, returns and calls.  Trace
    entries are tagged with source lines, so two entries describe the same
    event when their lines correspond, even if the variables were declared in
    a different order or a while loop replaces a for loop."""
    out = {}

    def add(s, r):
        if s is not None and r is not None:
            out.setdefault(s, r)

    for f in norm["functions"]:
        add(f.get("student_line"), f.get("reference_line"))
    for vlist in norm["variables"].values():
        for v in vlist:
            if v["confidence"] >= min_confidence:
                add(v["student_line"], v["reference_line"])
    for st in norm["structures"].values():
        for kind in ("loops", "conditionals", "assignments",
                     "initializations", "returns", "calls"):
            for p in st.get(kind, []):
                add(p["student_line"], p["reference_line"])
        for p in st["loops"]:
            add(p.get("student_step_line"), p.get("reference_step_line"))
    return out


def tracer_untraced_loop_vars(norm):
    """The tracer does not log the variable of a `for` header (`for (int i = 0;
    i < n; i++)`), but it does log `i = 0;` and `i++;` written as separate
    statements of a while loop. When one file uses a for loop and the other a
    while/do-while for the same loop, those extra entries are not real
    differences. Returns (student_set, reference_set) of (line, variable) to
    leave out of the trace comparison."""
    s_out, r_out = set(), set()
    for st in norm["structures"].values():
        for lp in st["loops"]:
            if lp["student_kind"] == lp["reference_kind"]:
                continue
            if lp["reference_kind"] == "for" and lp.get("student_variable"):
                s_out.update((ln, lp["student_variable"])
                             for ln in lp.get("student_var_lines", []))
            if lp["student_kind"] == "for" and lp.get("reference_variable"):
                r_out.update((ln, lp["reference_variable"])
                             for ln in lp.get("reference_var_lines", []))
    return s_out, r_out


def tracer_role_mapping(norm, min_confidence=0.5):
    """Mapping in the format mainc.py's tracer already uses:
    {(student_function, student_var): reference_var}"""
    out = {}
    for fn, vlist in norm["variables"].items():
        for v in vlist:
            if v["confidence"] >= min_confidence:
                out[(fn, v["student"])] = v["reference"]
    return out


def summarize(norm):
    lines = [f"Semantic normalization: {norm['student_file']} -> "
             f"{norm['reference_file']}"]
    if not norm["parse_ok"]:
        lines.append("  WARNING: a file has syntax errors; matches below are "
                     "low-confidence (see Phase 1 diagnostics)")
    for f in norm["functions"]:
        tag = "" if f["student"] == f["reference"] else \
            f" (renamed from {f['reference']})"
        lines.append(f"  function {f['student']}{tag}")
        for v in norm["variables"].get(f["student"], []):
            if v["renamed"] and v["confidence"] >= 0.5:
                lines.append(f"    {v['student']} <-> {v['reference']}  "
                             f"(confidence {v['confidence']})")
        for l in norm["structures"][f["student"]]["loops"]:
            if l["student_kind"] != l["reference_kind"]:
                verdict = "equivalent" if l["equivalent"] else (
                    "differs in " + ", ".join(l["differences"])
                    if l["differences"] else "not guaranteed equivalent")
                lines.append(f"    line {l['student_line']}: {l['note']} -> "
                             + verdict)
    lines.append(f"  {len(norm['differences'])} non-equivalent "
                 "operation(s)")
    for d in norm["differences"]:
        status = d.get("status", "different")
        if status == "missing_in_student":
            lines.append(f"    reference line {d['reference_line']} has no "
                         f"match in the student's code: {d['reference']!s}")
        elif status == "extra_in_student":
            lines.append(f"    student line {d['student_line']} has no match "
                         f"in the reference: {d['student']!s}")
        else:
            lines.append(f"    student line {d['student_line']} vs reference "
                         f"line {d['reference_line']}: {d['student']!s}  vs  "
                         f"{d['reference']!s}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description="Phase 2 semantic normalization")
    p.add_argument("reference")
    p.add_argument("student")
    p.add_argument("-o", "--output", help="write JSON here")
    p.add_argument("-q", "--quiet", action="store_true")
    a = p.parse_args(argv)
    if not ast_extractor.setup_libclang(verbose=False):
        sys.exit("libclang not found (try: pip install libclang)")
    norm = normalize_files(a.reference, a.student, a.output)
    if a.output:
        if not a.quiet:
            print(summarize(norm))
    else:
        print(json.dumps(norm, indent=2))


if __name__ == "__main__":
    main()