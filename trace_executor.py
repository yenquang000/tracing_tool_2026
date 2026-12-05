"""
trace_executor.py  --  Phase 5: Trace Execution

Compiles and traces the reference, original student and (optional) corrected
programs, runs each on identical test inputs, and writes one JSON document.

  python trace_executor.py --reference ref.c --student stu.c \
         [--corrected fixed.c] [--tests tests.json] -o traces.json

tests.json: [{"name": "t1", "stdin": "3\\n1 2 3\\n", "args": []}, ...]

NOTE: programs run with time/output limits but are NOT sandboxed. Run
untrusted submissions inside a container.
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import instrumenter

SCHEMA_VERSION = "5.0"
HERE = Path(__file__).resolve().parent
ROLES = ("reference", "student", "corrected")
BASE_FLAGS = ["-std=gnu11", "-g", "-include", "stdio.h", "-include", "assert.h"]
SANITIZE = ["-fsanitize=address,undefined", "-fsanitize=float-divide-by-zero",
            "-fno-sanitize-recover=all"]
DEFAULTS = {"timeout": 5.0, "compile_timeout": 30.0, "max_events": 20000,
            "max_output": 5 * 1024 * 1024, "sanitize": True}
_DIAG = re.compile(r"^(.*?):(\d+):(\d+): (warning|error|fatal error): (.*)$", re.M)


def _compiler():
    for c in ("gcc", "clang"):
        if shutil.which(c):
            return c
    raise RuntimeError("no C compiler (gcc or clang) in PATH")


def _extra_flags(cc):
    # makes uninitialized locals hold the same junk on every run
    return ["-ftrivial-auto-var-init=pattern"]


def _cc(args, cwd, opts):
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                           errors="replace", timeout=opts["compile_timeout"])
        return p.returncode == 0, p.stderr
    except subprocess.TimeoutExpired:
        return False, "compilation timed out"


def _diagnostics(stderr, src_name):
    return [{"severity": m[4], "message": m[5], "line": int(m[2]), "col": int(m[3])}
            for m in _DIAG.finditer(stderr) if Path(m[1]).name == src_name]


def build(source, workdir, opts):
    """Compile the program, traced. Returns a build record."""
    workdir.mkdir(parents=True)
    name = "program.c"
    shutil.copy(source, workdir / name)
    cc = _compiler()
    flags = BASE_FLAGS + _extra_flags(cc) + (SANITIZE if opts["sanitize"] else [])
    rec = {"status": "ok", "diagnostics": [], "message": None,
           "untraced": [], "exe": None}
    # 1) the untouched program: its errors are the student's errors
    ok, err = _cc([cc, *flags, "-Wall", "-c", name, "-o", "plain.o"], workdir, opts)
    rec["diagnostics"] = _diagnostics(err, name)
    if not ok:
        rec.update(status="compile_error", message=err.strip()[:4000])
        return rec
    # 2) the traced copy
    try:
        rec["untraced"] = instrumenter.instrument(str(workdir / name),
                                                  str(workdir / "traced.c"))
    except Exception as e:
        rec.update(status="instrumentation_error", message=str(e))
        return rec
    ok, err = _cc([cc, *flags, "-w", "-I", str(HERE), "-include", "trace_rt.h",
                   "-c", "traced.c", "-o", "traced.o"], workdir, opts)
    if ok:
        ok, err = _cc([cc, *flags, "-I", str(HERE), "traced.o",
                       str(HERE / "trace_rt.c"), "-o", "app", "-lm"], workdir, opts)
    if not ok:
        # a link error (e.g. no main) is the program's; anything else is ours
        status = "compile_error" if "undefined reference" in err else "instrumentation_error"
        rec.update(status=status, message=err.strip()[:4000])
        return rec
    rec["exe"] = workdir / "app"
    return rec


def _runtime_error(stderr):
    """Kind / message / original line from a sanitizer or assert report."""
    m = re.search(r"(?:program|traced)\.c:(\d+):\d+: runtime error: (.*)", stderr)
    if m:
        msg = m[2]
        kind = ("out_of_bounds" if "out of bounds" in msg else
                "division_by_zero" if "division by zero" in msg else
                "integer_overflow" if "overflow" in msg else
                "null_pointer" if "null pointer" in msg else "undefined_behavior")
        return {"kind": kind, "message": msg, "line": int(m[1])}
    m = re.search(r"AddressSanitizer: ([\w-]+)", stderr)
    if m:
        kind = m[1]
        loc = re.search(r"(?:program|traced)\.c:(\d+)", stderr)
        return {"kind": kind.replace("-", "_").lower(), "message": f"AddressSanitizer: {m[1]}",
                "line": int(loc[1]) if loc else None}
    m = re.search(r"(?:program|traced)\.c:(\d+): .*Assertion (.*) failed", stderr)
    if m:
        return {"kind": "assertion_failed", "message": m[2], "line": int(m[1])}
    return None


def _read_events(path):
    events, limit = [], False
    if path.exists():
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue                  # half-written line after a kill
                if e.get("limit"):
                    limit = True
                else:
                    events.append(e)
    return events, limit


def _limits(max_output):
    def set_limits():
        import resource
        # the trace file is bounded by max_events; this bounds stdout/stderr
        size = max(max_output, 32 * 1024 * 1024)
        resource.setrlimit(resource.RLIMIT_FSIZE, (size, size))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return set_limits if os.name == "posix" else None


def run_once(exe, test, opts):
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        trace = d / "trace.jsonl"
        env = dict(os.environ, P5_TRACE_FILE=str(trace),
                   P5_MAX_EVENTS=str(opts["max_events"]),
                   ASAN_OPTIONS="detect_leaks=0")
        timed_out = False
        with open(d / "in", "w+b") as fin, open(d / "out", "w+b") as fout, \
                open(d / "err", "w+b") as ferr:
            fin.write(test.get("stdin", "").encode())
            fin.seek(0)
            proc = subprocess.Popen(
                [str(exe), *map(str, test.get("args", []))], cwd=d, env=env,
                stdin=fin, stdout=fout, stderr=ferr, start_new_session=True,
                preexec_fn=_limits(opts["max_output"]))
            try:
                proc.wait(timeout=opts["timeout"])
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                try:                          # also kills forked children
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, AttributeError):
                    pass
                proc.kill()                   # for systems without killpg
                proc.wait()
            fout.seek(0)
            raw = fout.read(opts["max_output"] + 1)
            ferr.seek(0)
            stderr = ferr.read(20000).decode("utf-8", "replace")
        events, limit = _read_events(trace)

    rc = proc.returncode
    error = _runtime_error(stderr)
    sig = signal.Signals(-rc).name if rc < 0 else None
    if limit:
        status = "trace_limit"                # likely infinite loop / recursion
    elif len(raw) > opts["max_output"] or sig == "SIGXFSZ":
        status = "output_limit"
    elif timed_out:
        status = "timeout"
    elif error:
        status = "runtime_error"
    elif sig:
        status = "crashed"
    elif rc != 0:
        status = "nonzero_exit"
    else:
        status = "ok"
    last = events[-1] if events else None
    failed = status not in ("ok", "nonzero_exit")
    return {
        "status": status,
        "exit_code": None if (timed_out or sig) else rc,
        "signal": None if timed_out else sig,
        "error": error,
        # where execution had got to when it failed
        "last_location": ({"func": last["func"], "line": last["line"]}
                          if failed and last else None),
        "stdout": raw[:opts["max_output"]].decode("utf-8", "replace"),
        "stderr": stderr[:4000],
        # truncated = the trace does not cover a complete execution
        "truncated": failed,
        "events": events,
    }


def trace_programs(programs, tests=None, **options):
    """programs: {"reference": path, "student": path, "corrected": path}."""
    opts = {**DEFAULTS, **options}
    tests = tests or [{"name": "default", "stdin": "", "args": []}]
    names = [t.get("name") or f"test{i+1}" for i, t in enumerate(tests)]
    doc = {"schema_version": SCHEMA_VERSION, "options": opts,
           "programs": {}, "tests": []}
    with tempfile.TemporaryDirectory() as root:
        builds = {}
        for role, path in programs.items():
            b = builds[role] = build(path, Path(root) / role, opts)
            doc["programs"][role] = {
                "file": str(path), "build_status": b["status"],
                "diagnostics": b["diagnostics"], "message": b["message"],
                "untraced": b["untraced"]}
        for name, test in zip(names, tests):
            runs = {}
            for role, b in builds.items():
                if b["exe"] is None:
                    runs[role] = {"status": b["status"], "events": [],
                                  "stdout": "", "truncated": True}
                    continue
                first = run_once(b["exe"], test, opts)
                if first["status"] not in ("timeout",):
                    again = run_once(b["exe"], test, opts)
                    first["deterministic"] = all(
                        first[k] == again[k] for k in ("status", "stdout", "events"))
                else:
                    first["deterministic"] = None
                runs[role] = first
            doc["tests"].append({"name": name, "stdin": test.get("stdin", ""),
                                 "args": test.get("args", []), "runs": runs})
    return doc


def to_legacy_log(events, include_loop_headers=False):
    """Events -> the [(line, label, value)] list that mainc.compare_trace_logs
    takes. Branch/loop tests and for-header updates are left out by default,
    matching what the original tracer logged."""
    log = []
    for e in events:
        kind, line = e["kind"], e["line"]
        if kind == "enter":
            log.append((line, f"Entering {e['func']}", None))
        elif kind == "return":
            log.append((line, "Returning", e["value"] or "(void)"))
        elif kind in ("param", "decl", "assign") and e["type"] != "opaque":
            if include_loop_headers or not e["loop_header"]:
                value = str(e["code"]) if e["type"] == "char" else e["value"]
                log.append((line, e["var"], value))
    return log


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase 5: trace execution")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--student", required=True)
    ap.add_argument("--corrected")
    ap.add_argument("--tests", help="JSON list of {name, stdin, args}")
    ap.add_argument("-o", "--output", default="traces.json")
    ap.add_argument("--timeout", type=float, default=DEFAULTS["timeout"])
    ap.add_argument("--max-events", type=int, default=DEFAULTS["max_events"])
    ap.add_argument("--no-sanitize", action="store_true")
    a = ap.parse_args(argv)
    programs = {r: getattr(a, r) for r in ROLES if getattr(a, r)}
    for p in programs.values():
        if not os.path.isfile(p):
            ap.error(f"file not found: {p}")
    tests = None
    if a.tests:
        with open(a.tests) as f:
            tests = json.load(f)
    doc = trace_programs(programs, tests, timeout=a.timeout,
                         max_events=a.max_events, sanitize=not a.no_sanitize)
    with open(a.output, "w") as f:
        json.dump(doc, f, indent=1)
    for t in doc["tests"]:
        print(f"test {t['name']}:")
        for role, r in t["runs"].items():
            err = (r.get("error") or {})
            where = f" ({err['kind']} at line {err['line']})" if err else ""
            print(f"  {role:10} {r['status']}{where}, {len(r['events'])} events")
    print(f"-> wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
