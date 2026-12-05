"""
divergence_analyzer.py  --  Phase 6: Divergence Analysis
=========================================================

Compares the Phase 5 traces of the reference and the student program (and,
optionally, the corrected program) and answers three questions:

  1. Where do the two executions FIRST meaningfully differ?
  2. Which differences are UNDERLYING ERRORS (root causes) and which are only
     CONSEQUENCES of an earlier error (propagated differences)?
  3. Where is each underlying error in the ORIGINAL student file?

How it works
------------
* Alignment.  Every trace event gets a key that is written in the
  reference's vocabulary, using Phase 2:
      student function  -> reference function   (norm["functions"])
      student variable  -> reference variable    (norm["variables"])
      student line      -> reference line        (tracer_line_map)
  Values are NOT part of the key, so a wrong value does not break the
  alignment; only a different control flow does. The two key sequences are
  aligned with a longest-common-subsequence matcher (difflib); blocks that do
  not match are re-aligned with looser keys (no line numbers), so a statement
  that moved to a different line still pairs up.

* Data-flow classification.  While walking the aligned events, the analyzer
  keeps both programs' variable values per call frame, plus a "taint": for
  every variable whose value differs, the id of the root cause that made it
  differ. For each differing event it reads the statement from the Phase 1
  AST (both sides) and checks the variables that statement READS:
      - an input is already tainted      -> PROPAGATED (caused_by = its root)
      - all inputs have equal values      -> ROOT CAUSE (this statement is wrong)
      - some inputs are not traced (arrays, pointers, scanf targets)
                                          -> decided with Phase 2 static
                                             evidence (is this statement, or
                                             where the untraced input comes
                                             from, non-equivalent?)
  Control-flow differences (an extra / missing loop iteration, the other
  branch taken) are attributed to the branch or loop test that diverged just
  before them. Crashes, timeouts, runaway loops and different program output
  are recorded as divergences too and traced back the same way.

Usage
-----
    python divergence_analyzer.py --reference ref.c --student stu.c \\
        [--corrected fixed.c] [--traces traces.json] [--tests tests.json] \\
        -o divergence.json

    from divergence_analyzer import analyze_files
    result = analyze_files("ref.c", "stu.c", traces="traces.json")
"""
import argparse
import difflib
import json
import math
import os
import re
import sys

import ast_extractor
import semantic_normalizer as sn

SCHEMA_VERSION = "6.0"
MAX_ALIGN_EVENTS = 4000           # per side, after the common prefix
MAX_PROPAGATED_RECORDS = 150      # per test; root causes are always kept
OUTPUT_FUNCS = {"printf", "puts", "putchar", "fprintf", "fputs", "putc",
                "fputc", "fwrite", "write"}
_CALL = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_NOT_CALLS = {"if", "while", "for", "switch", "return", "sizeof", "_Alignof",
              "int", "float", "double", "char", "long", "short", "unsigned",
              "signed", "void", "_Bool", "bool"}
_FAILED = ("runtime_error", "crashed", "timeout", "trace_limit", "output_limit")
CONF = {"high": 0.9, "medium": 0.65, "low": 0.4}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _values_equal(a, b):
    if a == b:
        return True
    if a is None or b is None:
        return False
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return False
    if math.isnan(x) and math.isnan(y):
        return True
    return math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-9)


def _ev_value(e):
    if e is None:
        return None
    if e.get("type") == "char":
        return str(e.get("code"))
    return e.get("value")


def _show(e):
    if e is None:
        return None
    if e.get("type") == "char":
        return repr(e.get("value"))
    return e.get("value")


def _first_ident(text):
    ids = sn.identifiers(text or "")
    return ids[0] if ids else None


def _calls_in(text):
    return [c for c in _CALL.findall(text or "") if c not in _NOT_CALLS]


def _src_line(lines, n):
    if n and 1 <= n <= len(lines):
        return lines[n - 1].strip()
    return None


def _loop_text(kind, c):
    return (f"{kind} loop (start {c.get('start') or 'none'}; "
            f"condition {c.get('condition') or 'none'}; step {c.get('step') or 'none'})")


# --------------------------------------------------------------------------
# one side (reference or student): AST lookups and name mapping
# --------------------------------------------------------------------------

class _Side:
    """Everything the analyzer needs to know about one program. All variable
    keys are written in the REFERENCE's vocabulary: a matched student variable
    becomes its reference name, an unmatched one 'stu:name' / 'ref:name'."""

    def __init__(self, ast, src_lines, is_ref, fmap=None, vmaps=None):
        self.ast = ast
        self.lines = src_lines
        self.is_ref = is_ref
        self.fns = {f["name"]: f for f in ast["functions"] if f["is_definition"]}
        self.fmap = fmap or {n: n for n in self.fns}     # own func -> ref func
        self.vmaps = vmaps or {}                         # own func -> {own var: ref var}
        self.matched_ref = {}                            # func -> set of ref vars matched
        self.local_names = {n: {v["name"] for v in f["parameters"] + f["locals"]}
                            for n, f in self.fns.items()}

    # ---- naming --------------------------------------------------------
    def key(self, func, name):
        if name is None:
            return None
        if name in self.local_names.get(func, ()):
            if self.is_ref:
                return name if name in self.matched_ref.get(func, ()) else f"ref:{name}"
            vm = self.vmaps.get(func, {})
            return vm[name] if name in vm else f"stu:{name}"
        return name                                       # global / unknown

    def ref_func(self, func):
        return self.fmap.get(func, func)

    def reads(self, func, text, with_target=None):
        """Keys read by an expression (+ 'call:f' pseudo keys for calls)."""
        calls = set(_calls_in(text))
        keys = {self.key(func, i) for i in sn.identifiers(text or "")
                if i not in calls}
        keys |= {f"call:{self.ref_func(c)}" for c in calls if c in self.fns}
        if with_target:
            keys.add(self.key(func, with_target))
        keys.discard(None)
        return keys

    # ---- statements ----------------------------------------------------
    def statement(self, ev):
        """(reads, source_text, line, col) for the statement that produced
        trace event `ev`, looked up in the Phase 1 AST."""
        func, kind, line, var = ev["func"], ev["kind"], ev["line"], ev.get("var")
        fn = self.fns.get(func)
        text = _src_line(self.lines, line)
        if fn is None:
            return set(), text, line, ev.get("col")
        if kind in ("branch", "loop_test", "switch"):
            return self.reads(func, var), text, line, ev.get("col")
        if kind == "return":
            rs = [r for r in fn["returns"] if r["location"]["start_line"] == line]
            r = min(rs, key=lambda r: abs(r["location"]["start_col"] - (ev.get("col") or 0)),
                    default=None)
            return (self.reads(func, r["value"]) if r else set()), text, line, ev.get("col")
        if kind == "decl":
            cands = [v for v in fn["locals"] if v["name"] == var]
            v = next((c for c in cands if c["location"]["start_line"] == line),
                     cands[0] if cands else None)
            return (self.reads(func, v["initializer"]) if v else set()), text, line, ev.get("col")
        if kind == "assign":
            cands = [a for a in fn["assignments"] if a["location"]["start_line"] == line]
            a = next((c for c in cands if c["target"] == var), cands[0] if cands else None)
            if a is None:
                return set(), text, line, ev.get("col")
            tgt = _first_ident(a["target"])
            compound = a["operator"] != "="
            keys = self.reads(func, a.get("value"), tgt if compound else None)
            # an index or pointer used to pick the target is read too
            if a["target"].strip() != (tgt or ""):
                keys |= self.reads(func, a["target"]) - {self.key(func, tgt)}
            return keys, text, line, ev.get("col")
        return set(), text, line, ev.get("col")

    def call_site(self, caller, callee, after_line):
        """The call of `callee` inside `caller` that most likely made the
        current call: the first one at or after the caller's last traced line."""
        fn = self.fns.get(caller)
        if not fn:
            return None
        calls = [c for c in fn["calls"] if c["callee"] == callee]
        if not calls:
            return None
        calls.sort(key=lambda c: (c["location"]["start_line"], c["location"]["start_col"]))
        if after_line is not None:
            for c in calls:
                if c["location"]["start_line"] >= after_line:
                    return c
        return calls[-1]


# --------------------------------------------------------------------------
# Phase 2 static evidence
# --------------------------------------------------------------------------

class _Static:
    def __init__(self, norm, stu, ref):
        self.norm = norm
        self.flag_s, self.flag_r = {}, {}        # (func, line) -> difference
        self.missing_r = {}                      # (ref func, ref line) -> difference
        self.extra_s = {}                        # (stu func, stu line) -> difference
        self.by_target = {}                      # (stu func, ref key) -> [difference]
        self.output_calls = []
        fn_ref = {f["student"]: f["reference"] for f in norm.get("functions", [])}
        for d in norm.get("differences", []):
            f = d["function"]
            rf = fn_ref.get(f, f)
            st = d.get("status", "different")
            if st == "missing_in_student":
                self.missing_r[(rf, d["reference_line"])] = d
                continue
            if st == "extra_in_student":
                self.extra_s[(f, d["student_line"])] = d
            if d.get("student_line") is not None:
                self.flag_s.setdefault((f, d["student_line"]), d)
            if d.get("reference_line") is not None:
                self.flag_r.setdefault((rf, d["reference_line"]), d)
            if d["kind"] in ("initialization", "assignment") and d.get("student"):
                tgt = _first_ident(d["student"])
                if tgt:
                    self.by_target.setdefault((f, stu.key(f, tgt)), []).append(d)
            if d["kind"] == "call" and d.get("student"):
                callee = _CALL.match(d["student"].strip())
                if callee and callee.group(1) in OUTPUT_FUNCS:
                    self.output_calls.append(d)
        # loops that differ: the header line AND the line where the student
        # steps the loop variable (a while loop's i++ sits in the body)
        for f, st in norm.get("structures", {}).items():
            rf = fn_ref.get(f, f)
            for lp in st.get("loops", []):
                if lp["equivalent"]:
                    continue
                d = {"function": f, "kind": "loop", "status": "different",
                     "student_line": lp["student_line"],
                     "reference_line": lp["reference_line"],
                     "student": _loop_text(lp["student_kind"], lp["student_canonical"]),
                     "reference": _loop_text(lp["reference_kind"], lp["reference_canonical"]),
                     "loop_differences": lp["differences"]}
                for ln in (lp["student_line"], lp.get("student_step_line")):
                    if ln is not None:
                        self.flag_s[(f, ln)] = d
                for ln in (lp["reference_line"], lp.get("reference_step_line")):
                    if ln is not None:
                        self.flag_r[(rf, ln)] = d

    @staticmethod
    def relevant(d, ev):
        """A loop that differs only in its step does not make its condition
        wrong (and vice versa): blame a loop line only for the part of the
        loop that actually differs."""
        if d is None or ev is None or "loop_differences" not in d:
            return d
        diffs = set(d["loop_differences"])
        if ev["kind"] == "loop_test":
            return d if "condition" in diffs else None
        if ev["kind"] in ("decl", "assign"):
            return d if diffs & {"start", "step", "variable"} else None
        return None

    def flagged(self, s_ev, r_ev, stu_func=None):
        if s_ev is not None:
            d = self.relevant(self.flag_s.get((s_ev["func"], s_ev["line"])), s_ev)
            if d:
                return d
        if r_ev is not None:
            return self.relevant(self.flag_r.get((r_ev["func"], r_ev["line"])), r_ev)
        return None


# --------------------------------------------------------------------------
# alignment
# --------------------------------------------------------------------------

def _keys(side, events, line_map, loose):
    out = []
    for e in events:
        k, f = e["kind"], side.ref_func(e["func"])
        line = e["line"] if side.is_ref else line_map.get(e["line"], e["line"])
        if k in ("enter", "exit"):
            out.append((k, f))
        elif k == "param":
            out.append((k, f, side.key(e["func"], e["var"])))
        elif k in ("decl", "assign"):
            var = e.get("var") or ""
            base = side.key(e["func"], _first_ident(var))
            simple = var.strip() == (_first_ident(var) or "")
            tgt = base if simple else f"{base}[]"
            out.append(("write", f, tgt) if loose else ("write", f, line, tgt))
        elif k in ("branch", "loop_test", "switch", "return"):
            out.append((k, f) if loose else (k, f, line))
        else:
            out.append((k, f, line))
    return out


def align(ref_events, stu_events, ref_side, stu_side, line_map):
    """Pairs (ref_event | None, stu_event | None, how) in execution order."""
    rk = _keys(ref_side, ref_events, line_map, False)
    sk = _keys(stu_side, stu_events, line_map, False)
    out = []
    p = 0
    while p < len(rk) and p < len(sk) and rk[p] == sk[p]:
        out.append((ref_events[p], stu_events[p], "exact"))
        p += 1
    r_end = min(len(rk), p + MAX_ALIGN_EVENTS)
    s_end = min(len(sk), p + MAX_ALIGN_EVENTS)
    truncated = r_end < len(rk) or s_end < len(sk)
    R, S = ref_events[p:r_end], stu_events[p:s_end]
    sm = difflib.SequenceMatcher(None, rk[p:r_end], sk[p:s_end], autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out += [(R[i1 + t], S[j1 + t], "exact") for t in range(i2 - i1)]
        elif tag == "delete":
            out += [(R[i], None, "ref_only") for i in range(i1, i2)]
        elif tag == "insert":
            out += [(None, S[j], "stu_only") for j in range(j1, j2)]
        else:  # replace: try again without line numbers
            lr = _keys(ref_side, R[i1:i2], line_map, True)
            ls = _keys(stu_side, S[j1:j2], line_map, True)
            sub = difflib.SequenceMatcher(None, lr, ls, autojunk=False)
            for t2, a1, a2, b1, b2 in sub.get_opcodes():
                if t2 == "equal":
                    out += [(R[i1 + a1 + t], S[j1 + b1 + t], "moved")
                            for t in range(a2 - a1)]
                else:
                    out += [(R[i1 + i], None, "ref_only") for i in range(a1, a2)]
                    out += [(None, S[j1 + j], "stu_only") for j in range(b1, b2)]
    return _pair_reordered(out, ref_side, stu_side, line_map), truncated


def _pair_reordered(out, ref_side, stu_side, line_map, window=12):
    """Independent statements written in a different order (e.g. two
    declarations swapped) leave one unmatched event on each side. Pair a
    ref-only and a stu-only write with the same key when they are close."""
    ref_idx = [i for i, (r, s, h) in enumerate(out) if h == "ref_only"
               and r["kind"] in ("decl", "assign")]
    stu_idx = [j for j, (r, s, h) in enumerate(out) if h == "stu_only"
               and s["kind"] in ("decl", "assign")]
    if not ref_idx or not stu_idx:
        return out
    rkey = {i: _keys(ref_side, [out[i][0]], line_map, False)[0] for i in ref_idx}
    skey = {j: _keys(stu_side, [out[j][1]], line_map, False)[0] for j in stu_idx}
    used, drop = set(), set()
    out = list(out)
    for i in ref_idx:
        cands = [j for j in stu_idx if j not in used and skey[j] == rkey[i]
                 and abs(i - j) <= window]
        if not cands:
            continue
        j = min(cands, key=lambda j: abs(i - j))
        used.add(j)
        drop.add(i)
        out[j] = (out[i][0], out[j][1], "reordered")
    return [p for k, p in enumerate(out) if k not in drop]


# --------------------------------------------------------------------------
# the analysis proper
# --------------------------------------------------------------------------

class _Frame:
    def __init__(self, func):
        self.func = func
        self.vals = {}
        self.taint = {}
        self.last_line = None
        self.param_src = {}      # param key -> (caller frame, arg keys, call record)


class _Analysis:
    def __init__(self, ref_side, stu_side, static, line_map, test_name):
        self.r, self.s, self.st = ref_side, stu_side, static
        self.line_map = line_map
        self.test = test_name
        self.records = []
        self.rstack, self.sstack = [], []
        self.last_control = None
        self.last_path = None        # last record where the executions took different paths
        self.stopped_early = False   # set by analyze_run: a run ended abnormally
        self.unreached = None
        self.static_roots = {}

    # ---- records ---------------------------------------------------------
    def _new(self, **kw):
        rec = {"id": f"{self.test}:D{len(self.records) + 1}", "test": self.test}
        rec.update(kw)
        rec.setdefault("caused_by", None)
        rec.setdefault("evidence", [])
        self.records.append(rec)
        return rec

    def _root_of(self, rec):
        """Root id for taint: a propagated record's cause; for a root that
        repeats an earlier one (same statement, e.g. every loop iteration),
        the first occurrence, so all effects are counted once."""
        if rec.get("classification") != "root_cause":
            return rec.get("caused_by")
        if "repeat_of" not in rec:
            loc = rec.get("student") or {}
            first = next((r for r in self.records if r is not rec and
                          r.get("classification") == "root_cause" and not r.get("repeat_of")
                          and r["kind"] == rec["kind"] and
                          (r.get("student") or {}).get("function") == loc.get("function") and
                          (r.get("student") or {}).get("line") == loc.get("line")), None)
            rec["repeat_of"] = first["id"] if first else None
        return rec["repeat_of"] or rec["id"]

    def _order(self, rid):
        for i, r in enumerate(self.records):
            if r["id"] == rid:
                return i
        return 10 ** 9

    def _earliest(self, ids):
        ids = [i for i in ids if i]
        return min(ids, key=self._order) if ids else None

    def _loc(self, side, ev, line=None, col=None, text=None):
        if ev is None and line is None:
            return None
        ln = line if line is not None else ev["line"]
        return {"function": ev["func"] if ev else None, "line": ln,
                "col": col if col is not None else (ev.get("col") if ev else None),
                "code": text or _src_line(side.lines, ln),
                "variable": ev.get("var") if ev else None,
                "value": _show(ev)}

    # ---- input checking --------------------------------------------------
    def _check(self, keys, rf, sf):
        tainted, unknown, same = set(), set(), {}
        for k in keys:
            origin = (sf.taint.get(k) if sf else None) or (rf.taint.get(k) if rf else None)
            if origin:
                tainted.add(origin)
                continue
            rv = rf.vals.get(k) if rf else None
            sv = sf.vals.get(k) if sf else None
            if rv is not None and sv is not None and _values_equal(rv, sv):
                same[k] = sv
            elif rv is not None and sv is not None:
                tainted.add(None)        # differs but no known origin
            else:
                unknown.add(k)
        return tainted, unknown, same

    def _static_origins(self, keys, sf, depth=0):
        """Untraced inputs (arrays, pointers, scanf targets): follow them back
        through parameters to the caller's arguments, and look for a Phase 2
        difference that initialises or assigns them."""
        found, tainted = [], set()
        if sf is None or depth > 8:
            return found, tainted
        for k in keys:
            if k in sf.param_src:
                caller, arg_keys, _ = sf.param_src[k]
                for ak in arg_keys:
                    if caller.taint.get(ak):
                        tainted.add(caller.taint[ak])
                f2, t2 = self._static_origins(arg_keys, caller, depth + 1)
                found += f2
                tainted |= t2
            for d in self.st.by_target.get((sf.func, k), []):
                found.append(d)
        return found, tainted

    def _static_root(self, d, trigger):
        key = (d["function"], d.get("student_line"), d.get("reference_line"))
        if key in self.static_roots:
            return self.static_roots[key]
        rec = self._new(
            kind="untraced_difference", classification="root_cause",
            order=trigger.get("order"),
            confidence=CONF["medium"],
            student={"function": d["function"], "line": d.get("student_line"),
                     "col": None, "code": _src_line(self.s.lines, d.get("student_line")),
                     "variable": _first_ident(d.get("student")), "value": None},
            reference={"function": d["function"], "line": d.get("reference_line"),
                       "col": None, "code": _src_line(self.r.lines, d.get("reference_line")),
                       "variable": _first_ident(d.get("reference")), "value": None},
            static_difference=d,
            evidence=[f"Phase 2: `{d.get('student')}` is not equivalent to "
                      f"`{d.get('reference')}`",
                      "its value is not traced (array, pointer or input), but it "
                      f"flows into the divergent {trigger['kind']} at student line "
                      f"{(trigger.get('student') or {}).get('line')}"])
        self.static_roots[key] = rec["id"]
        return rec["id"]

    def _classify(self, rec, keys, rf, sf, s_ev, r_ev):
        """Fill classification / caused_by / confidence / evidence."""
        tainted, unknown, same = self._check(keys, rf, sf)
        static = self.st.flagged(s_ev, r_ev)
        if static:
            rec["static_difference"] = static
        if same:
            rec["evidence"].append("inputs equal in both runs: " + ", ".join(
                f"{k.split(':')[-1]}={v}" for k, v in sorted(same.items())))
        roots = {t for t in tainted if t}
        extra_roots = set()
        if unknown:
            found, t2 = self._static_origins(unknown, sf)
            roots |= t2
            extra_roots = {self._static_root(d, rec) for d in found}
            rec["evidence"].append("not traced (value unknown): " + ", ".join(
                sorted(k.split(":")[-1] for k in unknown)))
        if roots:
            first = self._earliest(roots)
            if static and not self._already_root(rec):
                rec.update(classification="root_cause", confidence=CONF["high"],
                           also_affected_by=sorted(roots, key=self._order))
                rec["evidence"].append("statement differs from the reference "
                                       "(Phase 2) AND an input was already wrong")
            else:
                rec.update(classification="propagated", caused_by=first,
                           confidence=CONF["high"])
                rec["evidence"].append(f"an input already differed because of {first}")
        elif static:
            rec.update(classification="root_cause", confidence=CONF["high"])
            rec["evidence"].append(f"Phase 2: `{static.get('student')}` is not "
                                   f"equivalent to `{static.get('reference')}`")
            if extra_roots:
                rec["also_affected_by"] = sorted(extra_roots, key=self._order)
        elif extra_roots:
            rec.update(classification="propagated",
                       caused_by=self._earliest(extra_roots), confidence=CONF["medium"])
        elif None in tainted:
            rec.update(classification="propagated", caused_by=None,
                       confidence=CONF["low"])
            rec["evidence"].append("an input differed earlier for an unknown reason")
        elif unknown:
            rec.update(classification="root_cause", confidence=CONF["medium"])
            rec["evidence"].append("inputs could not all be checked; no earlier "
                                   "difference explains this one")
        else:
            rec.update(classification="root_cause", confidence=CONF["high"])
            rec["evidence"].append("same inputs, different result: this statement "
                                   "computes something different")

    def _already_root(self, rec):
        loc = rec.get("student") or {}
        return any(r.get("classification") == "root_cause" and r is not rec and
                   (r.get("student") or {}).get("line") == loc.get("line") and
                   (r.get("student") or {}).get("function") == loc.get("function")
                   for r in self.records)

    # ---- state updates ---------------------------------------------------
    def _write(self, side, frame, ev, origin):
        if frame is None or ev is None:
            return None
        var = ev.get("var") or ""
        base = _first_ident(var)
        key = side.key(ev["func"], base)
        if var.strip() == (base or ""):
            frame.vals[key] = _ev_value(ev)
        if origin:
            frame.taint[key] = origin
        elif var.strip() == (base or ""):
            frame.taint.pop(key, None)
        return key

    def _set_both(self, key, rf, sf, origin):
        for f in (rf, sf):
            if f is None or key is None:
                continue
            if origin:
                f.taint[key] = origin
            else:
                f.taint.pop(key, None)

    # ---- main loop -------------------------------------------------------
    def run(self, pairs):
        pending = []
        for idx, (r_ev, s_ev, how) in enumerate(pairs):
            if r_ev is not None and s_ev is not None:
                self._flush(pending)
                pending = []
                self._pair(idx, r_ev, s_ev, how)
            else:
                pending.append((idx, r_ev, s_ev))
        self._flush(pending, tail=True)

    def _frames(self):
        return (self.rstack[-1] if self.rstack else None,
                self.sstack[-1] if self.sstack else None)

    def _enter(self, side, stack, ev):
        caller = stack[-1] if stack else None
        fr = _Frame(ev["func"])
        stack.append(fr)
        fn = side.fns.get(ev["func"])
        if caller is not None and fn is not None:
            call = side.call_site(caller.func, ev["func"], caller.last_line)
            if call:
                for i, p in enumerate(fn["parameters"]):
                    if i < len(call["arguments"]):
                        fr.param_src[side.key(ev["func"], p["name"])] = (
                            caller, side.reads(caller.func, call["arguments"][i]), call)
                        # an array/pointer argument that is already wrong
                        # makes the parameter wrong too
                        for ak in side.reads(caller.func, call["arguments"][i]):
                            if caller.taint.get(ak):
                                fr.taint[side.key(ev["func"], p["name"])] = caller.taint[ak]

    def _exit(self, stack, ev):
        if stack and stack[-1].func == ev["func"]:
            stack.pop()

    def _pair(self, idx, r_ev, s_ev, how):
        k = r_ev["kind"]
        if k == "enter":
            self._enter(self.r, self.rstack, r_ev)
            self._enter(self.s, self.sstack, s_ev)
            # parameters that inherited taint from the caller's arguments
            rf, sf = self._frames()
            for key, origin in list(rf.taint.items()) + list(sf.taint.items()):
                rf.taint.setdefault(key, origin)
                sf.taint.setdefault(key, origin)
            return
        if k == "exit":
            self._exit(self.rstack, r_ev)
            self._exit(self.sstack, s_ev)
            return
        rf, sf = self._frames()
        diff = not _values_equal(_ev_value(r_ev), _ev_value(s_ev))

        if k == "param":
            key = self.s.key(s_ev["func"], s_ev["var"])
            rsrc, ssrc = rf.param_src.get(key), sf.param_src.get(key)
            keys = (ssrc[1] if ssrc else set()) | (rsrc[1] if rsrc else set())
            rec = None
            if diff:
                call = ssrc[2] if ssrc else None
                cl = call["location"]["start_line"] if call else None
                rec = self._new(
                    kind="argument", order=idx, alignment=how,
                    student=self._loc(self.s, s_ev, line=cl,
                                      col=call["location"]["start_col"] if call else None),
                    reference=self._loc(self.r, r_ev,
                                        line=rsrc[2]["location"]["start_line"] if rsrc else None))
                rec["student"]["function"] = ssrc[0].func if ssrc else s_ev["func"]
                rec["student"]["parameter"] = s_ev["var"]
                rec["evidence"].append(f"parameter `{s_ev['var']}` of {s_ev['func']}() "
                                       f"is {_show(s_ev)}, reference gets {_show(r_ev)}")
                cr = ssrc[0] if ssrc else None
                crr = rsrc[0] if rsrc else None
                self._classify(rec, keys, crr, cr, None, None)
            rf.vals[key] = _ev_value(r_ev)
            sf.vals[key] = _ev_value(s_ev)
            self._set_both(key, rf, sf, self._root_of(rec) if rec else None)
            return

        if self.sstack:
            self.sstack[-1].last_line = s_ev["line"]
        if self.rstack:
            self.rstack[-1].last_line = r_ev["line"]

        s_keys, s_text, _, _ = self.s.statement(s_ev)
        r_keys, r_text, _, _ = self.r.statement(r_ev)
        rec = None
        if diff:
            kind = {"branch": "branch", "loop_test": "loop_condition",
                    "switch": "switch", "return": "return_value"}.get(k, "value")
            rec = self._new(kind=kind, order=idx, alignment=how,
                            student=self._loc(self.s, s_ev),
                            reference=self._loc(self.r, r_ev))
            self._classify(rec, s_keys | r_keys, rf, sf, s_ev, r_ev)
            if kind in ("branch", "loop_condition", "switch"):
                self.last_control = rec

        origin = self._root_of(rec) if rec else None
        if k in ("decl", "assign"):
            # equal value but computed from a tainted input: the error was
            # masked here, so the variable is clean again
            self._write(self.r, rf, r_ev, origin)
            key = self._write(self.s, sf, s_ev, origin)
            simple = (s_ev.get("var") or "").strip() == _first_ident(s_ev.get("var"))
            # an element write with an equal value keeps the array's taint
            if origin or simple:
                self._set_both(key, rf, sf, origin)
        elif k == "return":
            rcaller = self.rstack[-2] if len(self.rstack) > 1 else None
            scaller = self.sstack[-2] if len(self.sstack) > 1 else None
            ck = f"call:{self.r.ref_func(r_ev['func'])}"
            for fr, ev in ((rcaller, r_ev), (scaller, s_ev)):
                if fr is not None:
                    fr.vals[ck] = _ev_value(ev)
            self._set_both(ck, rcaller, scaller, origin)

    def _flush(self, items, tail=False):
        """A run of events that happen in only one program (extra / missing
        loop iterations, a branch taken differently, a missing statement)."""
        if not items:
            return
        meaningful = []
        for idx, r_ev, s_ev in items:
            ev = r_ev or s_ev
            side = self.r if r_ev else self.s
            stack = self.rstack if r_ev else self.sstack
            if ev["kind"] == "enter":
                self._enter(side, stack, ev)
                meaningful.append((idx, r_ev, s_ev))
                continue
            if ev["kind"] == "exit":
                self._exit(stack, ev)
                continue
            if stack:
                stack[-1].last_line = ev["line"]
            if ev["kind"] in ("decl", "assign", "param"):
                key = side.key(ev["func"], _first_ident(ev.get("var")))
                # a helper variable that exists in one program only is not a
                # divergence by itself; just carry its taint along
                if key and (key.startswith("stu:") or key.startswith("ref:")):
                    keys = side.statement(ev)[0]
                    fr = stack[-1] if stack else None
                    t = {fr.taint[k2] for k2 in keys if fr and fr.taint.get(k2)}
                    self._write(side, fr, ev, self._earliest(t))
                    continue
            meaningful.append((idx, r_ev, s_ev))
        if not meaningful:
            return
        r_only = [r for _, r, _ in meaningful if r]
        s_only = [s for _, _, s in meaningful if s]
        first_idx = meaningful[0][0]
        anchor_s = s_only[0] if s_only else None
        anchor_r = r_only[0] if r_only else None
        missing = [e for e in r_only if (e["func"], e["line"]) in self.st.missing_r]
        extra = [e for e in s_only if (e["func"], e["line"]) in self.st.extra_s]
        if tail and self.stopped_early and not (missing or extra):
            # one program stopped (crash, timeout, runaway loop): what it
            # never reached is a consequence of that, decided in finish()
            self.unreached = self._new(
                kind="unreached", order=first_idx, alignment="unmatched",
                classification="propagated", confidence=CONF["high"],
                student=None, reference=self._loc(self.r, anchor_r) if anchor_r else None,
                events_reference=len(r_only), events_student=len(s_only),
                evidence=["the other program stopped before reaching these events"])
            return
        loopdiff = [e for e in r_only + s_only
                    if ((self.st.flagged(e, None) if e in s_only else
                         self.st.flagged(None, e)) or {}).get("kind") == "loop"]
        rec = self._new(
            kind="control_flow", order=first_idx, alignment="unmatched",
            student=self._loc(self.s, anchor_s) if anchor_s else
            {"function": self.sstack[-1].func if self.sstack else None,
             "line": self.sstack[-1].last_line if self.sstack else None,
             "col": None, "code": _src_line(self.s.lines, self.sstack[-1].last_line)
             if self.sstack else None, "variable": None, "value": None,
             "note": "statement(s) missing after this line"},
            reference=self._loc(self.r, anchor_r) if anchor_r else None,
            only_in_reference=[{"line": e["line"], "kind": e["kind"], "var": e.get("var"),
                                "value": _show(e)} for e in r_only[:20]],
            only_in_student=[{"line": e["line"], "kind": e["kind"], "var": e.get("var"),
                              "value": _show(e)} for e in s_only[:20]],
            events_reference=len(r_only), events_student=len(s_only))
        d = (self.st.missing_r.get((missing[0]["func"], missing[0]["line"])) if missing
             else self.st.extra_s.get((extra[0]["func"], extra[0]["line"])) if extra
             else None)
        if d is None and loopdiff:
            e = loopdiff[0]
            d = (self.st.flag_s if e in s_only else self.st.flag_r)[(e["func"], e["line"])]
        flagged_any = None
        if d is None:
            for e in r_only:
                flagged_any = flagged_any or self.st.flagged(None, e)
            for e in s_only:
                flagged_any = flagged_any or self.st.flagged(e, None)
        if d is not None:
            rec["kind"] = ("missing_statement" if missing else
                           "extra_statement" if extra else "loop_structure")
            rec["static_difference"] = d
            rec.update(classification="root_cause", confidence=CONF["high"])
            rec["evidence"].append(
                f"Phase 2: {d.get('status', 'different')} {d['kind']} "
                f"(student `{d.get('student')}`, reference `{d.get('reference')}`)")
            if missing and d.get("reference_line"):
                rec["reference"] = self._loc(self.r, missing[0])
            if not missing and d.get("student_line"):
                # point at the loop / statement itself, not at the event anchor
                rec["student"] = {"function": d["function"], "line": d["student_line"],
                                  "col": None,
                                  "code": _src_line(self.s.lines, d["student_line"]),
                                  "variable": None, "value": None}
        elif flagged_any is not None:
            d = flagged_any
            rec["kind"] = "statement_difference"
            rec["static_difference"] = d
            rec.update(classification="root_cause", confidence=CONF["high"])
            rec["evidence"].append(f"Phase 2: `{d.get('student')}` is not equivalent to "
                                   f"`{d.get('reference')}`; the two programs log "
                                   "different events there")
            if d.get("student_line"):
                rec["student"] = {"function": d["function"], "line": d["student_line"],
                                  "col": None, "code": _src_line(self.s.lines, d["student_line"]),
                                  "variable": _first_ident(d.get("student")), "value": None}
            if anchor_r is not None:
                rec["reference"] = self._loc(self.r, anchor_r)
        elif self.last_control is not None:
            lc = self.last_control
            rec.update(classification="propagated", caused_by=self._root_of(lc),
                       confidence=CONF["high"])
            rec["evidence"].append(
                f"follows the different {lc['kind'].replace('_', ' ')} at student line "
                f"{lc['student']['line']} ({lc['id']})")
        else:
            rec.update(classification="root_cause", confidence=CONF["low"])
            rec["evidence"].append("one program executes statements the other does "
                                   "not, and no earlier difference explains it")
        origin = self._root_of(rec)
        self.last_path = rec
        rf, sf = self._frames()
        for e in r_only:
            if e["kind"] in ("decl", "assign", "param"):
                key = self._write(self.r, rf, e, origin)
                self._set_both(key, rf, sf, origin)
        for e in s_only:
            if e["kind"] in ("decl", "assign", "param"):
                key = self._write(self.s, sf, e, origin)
                self._set_both(key, rf, sf, origin)
            if e["kind"] in ("branch", "loop_test"):
                self.last_control = self.last_control or rec

    # ---- end of run: termination and output -----------------------------
    def finish(self, r_run, s_run, n_pairs):
        rf, sf = self._frames()
        any_root = next((r["id"] for r in self.records
                         if r["classification"] == "root_cause"), None)
        s_status, r_status = s_run.get("status"), r_run.get("status")
        if s_status != r_status and (s_status in _FAILED or r_status in _FAILED
                                     or "nonzero_exit" in (s_status, r_status)):
            err = s_run.get("error") or {}
            last = s_run.get("last_location") or {}
            line = err.get("line") or last.get("line")
            func = last.get("func") or (sf.func if sf else None)
            rec = self._new(
                kind="abnormal_termination", order=n_pairs,
                student={"function": func, "line": line, "col": None,
                         "code": _src_line(self.s.lines, line), "variable": None,
                         "value": None, "status": s_status,
                         "error": err or None, "signal": s_run.get("signal")},
                reference={"status": r_status, "exit_code": r_run.get("exit_code")},
            )
            msg = {"trace_limit": "never finished (runaway loop or recursion)",
                   "timeout": "timed out",
                   "output_limit": "printed far too much output",
                   "runtime_error": f"stopped with {err.get('kind', 'a runtime error')}",
                   "crashed": f"crashed ({s_run.get('signal')})",
                   "nonzero_exit": f"exited with code {s_run.get('exit_code')}"}
            rec["evidence"].append(f"student program {msg.get(s_status, s_status)}; "
                                   f"reference: {r_status}")
            keys = set()
            if sf and func in self.s.fns and line:
                fn = self.s.fns[func]
                texts = [a.get("value") for a in fn["assignments"]
                         if a["location"]["start_line"] == line]
                texts += [a.get("target") for a in fn["assignments"]
                          if a["location"]["start_line"] == line]
                texts += [c["condition"] for c in fn["conditionals"] + fn["loops"]
                          if c["location"]["start_line"] == line and c.get("condition")]
                texts += [v.get("initializer") for v in fn["locals"]
                          if v["location"]["start_line"] == line]
                texts += [r.get("value") for r in fn["returns"]
                          if r["location"]["start_line"] == line]
                for t in texts:
                    keys |= self.s.reads(func, t)
            tainted, unknown, same = self._check(keys, rf if rf and sf and rf.func ==
                                                 self.s.ref_func(sf.func) else None, sf)
            roots = {t for t in tainted if t}
            if roots:
                rec.update(classification="propagated", caused_by=self._earliest(roots),
                           confidence=CONF["high"])
                rec["evidence"].append("the failing statement uses a value that was "
                                       "already wrong")
            elif s_status in ("trace_limit", "timeout") and self.last_control:
                rec.update(classification="propagated",
                           caused_by=self._root_of(self.last_control),
                           confidence=CONF["high"])
                rec["evidence"].append("the loop/branch that diverged earlier never "
                                       "lets the program finish")
            elif (self.last_control or self.last_path) and s_status in _FAILED:
                rec.update(classification="propagated",
                           caused_by=self._root_of(self.last_control or self.last_path),
                           confidence=CONF["medium"])
                rec["evidence"].append("happens on a path the reference never takes")
            else:
                rec.update(classification="root_cause",
                           confidence=CONF["high"] if line else CONF["low"])
                rec["evidence"].append("no earlier difference explains the failure")
            if self.unreached is not None:
                self.unreached["caused_by"] = self._root_of(rec)
        if self.unreached is not None and not self.unreached.get("caused_by"):
            self.unreached["caused_by"] = next(
                (self._root_of(r) for r in self.records
                 if r.get("classification") == "root_cause"), None)
        # observable output
        s_out, r_out = s_run.get("stdout", ""), r_run.get("stdout", "")
        if s_out != r_out and s_status not in _FAILED:
            sl, rl = s_out.splitlines(), r_out.splitlines()
            n = next((i for i in range(max(len(sl), len(rl)))
                      if (sl[i] if i < len(sl) else None) != (rl[i] if i < len(rl) else None)), 0)
            rec = self._new(
                kind="output", order=n_pairs + 1,
                student={"function": None, "line": None, "col": None, "code": None,
                         "variable": "stdout", "value": sl[n] if n < len(sl) else None,
                         "output_line": n + 1},
                reference={"variable": "stdout", "value": rl[n] if n < len(rl) else None,
                           "output_line": n + 1})
            out_diffs = self.st.output_calls
            roots = [r["id"] for r in self.records if r.get("classification") == "root_cause"
                     and r is not rec]
            if out_diffs:
                d = out_diffs[0]
                rec["student"].update(function=d["function"], line=d["student_line"],
                                      code=_src_line(self.s.lines, d["student_line"]))
                rec["reference"]["line"] = d["reference_line"]
                rec["static_difference"] = d
                rec.update(classification="root_cause", confidence=CONF["high"])
                rec["evidence"].append(f"Phase 2: output call `{d['student']}` differs "
                                       f"from `{d['reference']}`")
                if roots:
                    rec["also_affected_by"] = roots[:1]
            elif roots:
                rec.update(classification="propagated", caused_by=roots[0],
                           confidence=CONF["high"])
                rec["evidence"].append("output differs because the printed values "
                                       "were already wrong")
            else:
                rec.update(classification="root_cause", confidence=CONF["low"])
                rec["evidence"].append("output differs but every traced value matched")


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------

def _describe(rec):
    s, r = rec.get("student") or {}, rec.get("reference") or {}
    k = rec["kind"]
    where = f"line {s.get('line')}" if s.get("line") else "an unknown line"
    if k == "value":
        return (f"`{s.get('variable')}` becomes {s.get('value')} at {where}, "
                f"reference gets {r.get('value')}")
    if k == "return_value":
        return f"{s.get('function')}() returns {s.get('value')}, reference returns {r.get('value')}"
    if k in ("branch", "loop_condition", "switch"):
        taken = {"1": "true", "0": "false"}
        return (f"condition `{s.get('variable')}` at {where} is "
                f"{taken.get(str(s.get('value')), s.get('value'))}, reference: "
                f"{taken.get(str(r.get('value')), r.get('value'))}")
    if k == "argument":
        return (f"call at {where} passes {s.get('value')} as `{s.get('parameter')}`, "
                f"reference passes {r.get('value')}")
    if k == "missing_statement":
        return (f"reference line {r.get('line')} (`{r.get('code')}`) has no "
                f"counterpart in the student's code")
    if k == "statement_difference":
        d = rec.get("static_difference") or {}
        return (f"`{d.get('student')}` (student) vs `{d.get('reference')}` (reference): "
                f"the runs record different events here")
    if k == "extra_statement":
        return f"student line {s.get('line')} (`{s.get('code')}`) does not exist in the reference"
    if k == "loop_structure":
        d = rec.get("static_difference") or {}
        return (f"loop differs in {', '.join(d.get('loop_differences') or ['shape'])}: "
                f"student {d.get('student')}, reference {d.get('reference')}")
    if k == "unreached":
        return (f"{rec.get('events_reference', 0)} reference event(s) never happen in the "
                "student run because it stopped early")
    if k == "control_flow":
        return (f"execution paths differ: {rec.get('events_student', 0)} event(s) only in "
                f"the student run, {rec.get('events_reference', 0)} only in the reference")
    if k == "abnormal_termination":
        return f"student program {s.get('status')} near {where}"
    if k == "output":
        return (f"printed `{s.get('value')}` where the reference printed "
                f"`{r.get('value')}` (output line {s.get('output_line')})")
    if k == "untraced_difference":
        d = rec.get("static_difference") or {}
        return f"`{d.get('student')}` differs from reference `{d.get('reference')}`"
    return k


def analyze_run(ref_run, stu_run, ref_side, stu_side, static, line_map, test_name):
    pairs, truncated = align(ref_run.get("events", []), stu_run.get("events", []),
                             ref_side, stu_side, line_map)
    a = _Analysis(ref_side, stu_side, static, line_map, test_name)
    a.stopped_early = (stu_run.get("status") in _FAILED or ref_run.get("status") in _FAILED)
    a.run(pairs)
    a.finish(ref_run, stu_run, len(pairs))
    for r in a.records:
        r["description"] = _describe(r)
    a.records.sort(key=lambda r: (r.get("order") or 0))
    dyn = [r for r in a.records if r["kind"] != "untraced_difference"]
    first = dyn[0]["id"] if dyn else None
    effects = {}
    for r in a.records:
        if r["classification"] == "propagated" and r.get("caused_by"):
            effects[r["caused_by"]] = effects.get(r["caused_by"], 0) + 1
    # keep every root cause, but only the first propagated effects
    records, omitted, kept = [], 0, 0
    for r in a.records:
        if r["classification"] == "propagated" and r["kind"] not in (
                "output", "abnormal_termination"):
            if kept >= MAX_PROPAGATED_RECORDS:
                omitted += 1
                continue
            kept += 1
        records.append(r)
    observable = (ref_run.get("stdout") != stu_run.get("stdout") or
                  ref_run.get("status") != stu_run.get("status") or
                  ref_run.get("exit_code") != stu_run.get("exit_code"))
    return {
        "test": test_name,
        "reference_status": ref_run.get("status"),
        "student_status": stu_run.get("status"),
        "deterministic": {"reference": ref_run.get("deterministic"),
                          "student": stu_run.get("deterministic")},
        "aligned_events": len(pairs),
        "alignment_truncated": truncated,
        "matches_reference": not a.records,
        # did the divergence change what the program prints / how it ends?
        "observable_difference": observable,
        "first_divergence": first,
        "omitted_propagated": omitted,
        "effects_by_root": effects,
        "divergences": records,
    }


def _root_summary(tests, stu_lines):
    groups = {}
    for t in tests:
        effects = t.get("effects_by_root", {})
        for r in t.get("divergences", []):
            if r["classification"] != "root_cause":
                continue
            s = r.get("student") or {}
            key = (s.get("function"), s.get("line"), r["kind"])
            g = groups.get(key)
            if g is None:
                d = r.get("static_difference") or {}
                if r["kind"] == "missing_statement":
                    s = dict(s, code="(missing here) " + str((r.get("reference") or {}).get("code")))
                g = groups[key] = {
                    "function": s.get("function"), "line": s.get("line"),
                    "col": s.get("col"), "code": s.get("code"),
                    "kind": r["kind"], "description": r["description"],
                    "reference_line": (r.get("reference") or {}).get("line"),
                    "reference_code": (r.get("reference") or {}).get("code"),
                    "static_difference": ({"student": d.get("student"),
                                           "reference": d.get("reference"),
                                           "kind": d.get("kind")} if d else None),
                    "confidence": r["confidence"], "evidence": r["evidence"],
                    "first_seen": {"test": t["test"], "divergence": r["id"],
                                   "order": r.get("order") or 0},
                    "tests": [], "occurrences": 0, "downstream_effects": 0,
                    "dynamic": r["kind"] != "untraced_difference",
                }
            g["occurrences"] += 1
            g["downstream_effects"] += effects.get(r["id"], 0)
            g["confidence"] = max(g["confidence"], r["confidence"])
            if t["test"] not in g["tests"]:
                g["tests"].append(t["test"])
    out = sorted(groups.values(), key=lambda g: (
        -len(g["tests"]), g["first_seen"]["order"], not g["dynamic"], -g["confidence"]))
    for i, g in enumerate(out, 1):
        g["rank"] = i
    return out


def analyze(traces, norm, ref_ast, stu_ast, ref_lines, stu_lines, role="student"):
    """Phase 6 on already-loaded data. `role` selects which traced program is
    compared with the reference ("student" or "corrected")."""
    vmaps = {}
    for f, vlist in norm.get("variables", {}).items():
        vmaps[f] = {v["student"]: v["reference"] for v in vlist if v["confidence"] >= 0.5}
    fmap = {f["student"]: f["reference"] for f in norm.get("functions", [])}
    ref_side = _Side(ref_ast, ref_lines, True)
    stu_side = _Side(stu_ast, stu_lines, False, fmap, vmaps)
    for f, vm in vmaps.items():
        ref_side.matched_ref[fmap.get(f, f)] = set(vm.values())
    static = _Static(norm, stu_side, ref_side)
    line_map = sn.tracer_line_map(norm)

    progs = traces.get("programs", {})
    result = {"schema_version": SCHEMA_VERSION, "role": role,
              "reference_file": progs.get("reference", {}).get("file"),
              "student_file": progs.get(role, {}).get("file"),
              "status": "ok", "warnings": [], "tests": []}
    pb = progs.get(role, {})
    if pb.get("build_status") != "ok":
        diags = [d for d in pb.get("diagnostics", []) if d["severity"] in ("error", "fatal error")]
        d0 = diags[0] if diags else {}
        result["status"] = pb.get("build_status")
        result["root_causes"] = [{
            "rank": 1, "kind": "compile_error" if pb.get("build_status") == "compile_error"
            else "instrumentation_error",
            "function": None, "line": d0.get("line"), "col": d0.get("col"),
            "code": _src_line(stu_lines, d0.get("line")),
            "description": d0.get("message") or (pb.get("message") or "")[:300],
            "confidence": CONF["high"] if d0 else CONF["low"],
            "evidence": ["the program could not be built, so nothing was traced"],
            "tests": [], "occurrences": 1, "downstream_effects": 0}]
        result["first_divergence"] = None
        return result
    if progs.get("reference", {}).get("build_status") != "ok":
        result["status"] = "reference_failed"
        result["warnings"].append("the reference program did not build")
        result["root_causes"] = []
        return result
    if not norm.get("parse_ok", True):
        result["warnings"].append("a file has syntax errors; matches are low-confidence")

    for t in traces.get("tests", []):
        runs = t["runs"]
        if role not in runs or "reference" not in runs:
            continue
        rr, sr = runs["reference"], runs[role]
        if rr.get("status") not in ("ok", "nonzero_exit"):
            result["warnings"].append(f"test {t['name']}: the reference itself ended with "
                                      f"{rr.get('status')}; its trace is incomplete")
        for who, run in (("reference", rr), (role, sr)):
            if run.get("deterministic") is False:
                result["warnings"].append(f"test {t['name']}: {who} is not deterministic "
                                          "(uninitialised memory or randomness?)")
        result["tests"].append(analyze_run(rr, sr, ref_side, stu_side, static,
                                           line_map, t["name"]))
    result["root_causes"] = _root_summary(result["tests"], stu_lines)
    first = None
    for t in result["tests"]:
        if t["first_divergence"]:
            first = next(r for r in t["divergences"] if r["id"] == t["first_divergence"])
            break
    result["first_divergence"] = first
    result["matches_reference"] = all(t["matches_reference"] for t in result["tests"])
    result["divergence_counts"] = {
        "root_cause": len(result["root_causes"]),
        "repeated_root": sum(bool(r.get("repeat_of"))
                             for t in result["tests"] for r in t["divergences"]),
        "propagated": sum(r["classification"] == "propagated"
                          for t in result["tests"] for r in t["divergences"])
        + sum(t.get("omitted_propagated", 0) for t in result["tests"]),
    }
    return result


def _read_lines(path):
    with open(path, errors="replace") as f:
        return f.read().splitlines()


def analyze_files(reference, student, corrected=None, traces=None, tests=None,
                  normalization=None, out_path=None, **trace_options):
    """Convenience wrapper: runs whatever is missing (Phase 1, 2 and 5) and
    then Phase 6 for the student and, if given, the corrected program."""
    if not ast_extractor.setup_libclang(verbose=False):
        raise RuntimeError("libclang not found (set LIBCLANG_PATH)")
    if isinstance(traces, str):
        with open(traces) as f:
            traces = json.load(f)
    if traces is None:
        import trace_executor
        progs = {"reference": reference, "student": student}
        if corrected:
            progs["corrected"] = corrected
        traces = trace_executor.trace_programs(progs, tests, **trace_options)
    ref_ast = ast_extractor.extract_ast(reference)
    out = {"schema_version": SCHEMA_VERSION}
    for role, path in (("student", student), ("corrected", corrected)):
        if not path or role not in traces.get("programs", {}):
            continue
        stu_ast = ast_extractor.extract_ast(path)
        if role == "student" and normalization is not None:
            norm = normalization if isinstance(normalization, dict) else \
                json.load(open(normalization))
        else:
            norm = sn.normalize(ref_ast, stu_ast)
        out[role] = analyze(traces, norm, ref_ast, stu_ast, _read_lines(reference),
                            _read_lines(path), role)
    if "corrected" in out:
        c = out["corrected"]
        out["corrected_check"] = {
            "matches_reference": c.get("matches_reference", False),
            "build_status": c.get("status"),
            "remaining_root_causes": c.get("root_causes", []),
        }
    if out_path:
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
    return out


def summarize(result):
    lines = []
    for role in ("student", "corrected"):
        r = result.get(role)
        if not r:
            continue
        lines.append(f"Divergence analysis ({role}: {r.get('student_file')} vs "
                     f"{r.get('reference_file')})")
        for w in r.get("warnings", []):
            lines.append(f"  warning: {w}")
        if r.get("status") not in ("ok",):
            lines.append(f"  status: {r['status']}")
        if r.get("matches_reference"):
            lines.append("  traces match the reference on every test")
            continue
        fd = r.get("first_divergence")
        if fd:
            lines.append(f"  first divergence: {fd['description']} "
                         f"[{fd['classification']}]")
        c = r.get("divergence_counts")
        if c:
            lines.append(f"  {c['root_cause']} distinct root cause(s), "
                         f"{c['propagated']} propagated divergence(s)")
        quiet = [t["test"] for t in r.get("tests", [])
                 if not t["matches_reference"] and not t["observable_difference"]]
        if quiet:
            lines.append(f"  traces differ but output is the same in: {', '.join(quiet)}")
        for g in r.get("root_causes", []):
            where = (f"{g['function']}() line {g['line']}" if g.get("function")
                     else f"line {g.get('line')}")
            lines.append(f"  #{g['rank']} {where}: {g.get('code') or ''}")
            lines.append(f"      {g['description']}  (confidence {g['confidence']}, "
                         f"{g.get('downstream_effects', 0)} downstream effect(s))")
    if "corrected_check" in result:
        lines.append("  corrected program matches reference: "
                     f"{result['corrected_check']['matches_reference']}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 6: divergence analysis")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--corrected")
    ap.add_argument("--traces", help="Phase 5 traces.json (traced now if omitted)")
    ap.add_argument("--normalization", help="Phase 2 normalization.json (optional)")
    ap.add_argument("--tests", help="JSON list of {name, stdin, args}")
    ap.add_argument("-o", "--output", default="divergence.json")
    a = ap.parse_args(argv)
    tests = json.load(open(a.tests)) if a.tests else None
    res = analyze_files(a.reference, a.student, a.corrected, a.traces, tests,
                        a.normalization, a.output)
    print(summarize(res))
    print(f"-> wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
