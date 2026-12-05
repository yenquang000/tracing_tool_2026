"""
ast_extractor.py  --  Phase 1: AST Extraction for the Tracing Tool
=====================================================================

Walks a C file with libclang and produces one JSON document that describes
the program's structure:

  * functions (signature, return type, parameters)
  * variables (locals, globals, parameters) with scope + every place they are used
  * loops (for / while / do-while) with init / condition / increment
  * conditionals (if / else-if / switch / ternary)
  * assignments (=, +=, ..., ++, --)
  * function calls and return statements
  * struct / typedef declarations
  * compiler diagnostics (syntax errors -> "incorrect recall")

Every item carries a source location (file, start/end line + column) that
points into the ORIGINAL student file, so later phases can map a detected
error straight back to the line the student wrote. Nothing here modifies the
student's code.

Usage (command line):
    python ast_extractor.py stu.c                 # print JSON to stdout
    python ast_extractor.py stu.c -o stu.ast.json # write JSON to a file
    python ast_extractor.py ref.c stu.c --outdir ast_out

Usage (from Python):
    from ast_extractor import setup_libclang, extract_ast
    setup_libclang()
    data = extract_ast("stu.c")
"""

import argparse
import glob
import json
import os
import sys

from clang.cindex import (Config, CursorKind, Index, TranslationUnit,
                          TypeKind)

SCHEMA_VERSION = "1.0"

# --------------------------------------------------------------------------
# libclang discovery
# --------------------------------------------------------------------------

# Checked in order. LIBCLANG_PATH (env var) always wins.
_LIBCLANG_CANDIDATES = [
    # macOS: Homebrew (Apple Silicon, then Intel), Xcode CLT, full Xcode
    "/opt/homebrew/opt/llvm/lib/libclang.dylib",
    "/usr/local/opt/llvm/lib/libclang.dylib",
    "/Library/Developer/CommandLineTools/usr/lib/libclang.dylib",
    "/Applications/Xcode.app/Contents/Developer/Toolchains/"
    "XcodeDefault.xctoolchain/usr/lib/libclang.dylib",
    # Windows
    "C:/Program Files/LLVM/bin/libclang.dll",
    "C:/Program Files (x86)/LLVM/bin/libclang.dll",
]
# Linux: any installed llvm-N, newest first
_LIBCLANG_GLOBS = [
    "/usr/lib/llvm-*/lib/libclang.so",
    "/usr/lib/llvm-*/lib/libclang.so.*",
    "/usr/lib/llvm-*/lib/libclang-*.so*",
    "/usr/lib/x86_64-linux-gnu/libclang-*.so*",
    "/usr/lib/aarch64-linux-gnu/libclang-*.so*",
    "/usr/lib64/libclang.so*",
]

_libclang_ready = False


def _llvm_version_key(path):
    """Sort key so /usr/lib/llvm-18 comes before /usr/lib/llvm-14."""
    import re
    m = re.search(r"llvm-(\d+)|libclang-(\d+)", path)
    return -int(m.group(1) or m.group(2)) if m else 0


def find_libclang():
    """Return the path of a usable libclang library, or None."""
    env = os.environ.get("LIBCLANG_PATH")
    if env and os.path.exists(env):
        return env
    for path in _LIBCLANG_CANDIDATES:
        if os.path.exists(path):
            return path
    found = []
    for pattern in _LIBCLANG_GLOBS:
        found.extend(glob.glob(pattern))
    found = sorted(sorted(set(found)), key=_llvm_version_key)
    return found[0] if found else None


def setup_libclang(verbose=True):
    """Point the clang Python bindings at libclang. Safe to call repeatedly."""
    global _libclang_ready
    if _libclang_ready or Config.loaded:
        _libclang_ready = True
        return True
    path = find_libclang()
    if not path:
        # 'pip install libclang' ships its own library and loads it by default
        try:
            Index.create()
            _libclang_ready = True
            if verbose:
                print("Using libclang bundled with the Python 'libclang' package")
            return True
        except Exception:
            pass
        if verbose:
            print("Error: libclang not found. Install LLVM/Clang, or set the "
                  "LIBCLANG_PATH environment variable to the libclang file "
                  "(libclang.dylib / libclang.so / libclang.dll).")
        return False
    Config.set_library_file(path)
    _libclang_ready = True
    if verbose:
        print(f"Found libclang at: {path}")
    return True


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

ASSIGNMENT_OPERATORS = {"=", "+=", "-=", "*=", "/=", "%=",
                        "&=", "|=", "^=", "<<=", ">>="}

_LOOP_KINDS = {
    CursorKind.FOR_STMT: "for",
    CursorKind.WHILE_STMT: "while",
    CursorKind.DO_STMT: "do_while",
}


def type_category(ctype):
    """Coarse, stable type bucket used by later phases.
    One of: int, char, float, double, bool, pointer, array, struct, enum,
    void, other."""
    t = ctype.get_canonical()
    k = t.kind
    if k == TypeKind.POINTER:
        return "pointer"
    if k in (TypeKind.CONSTANTARRAY, TypeKind.INCOMPLETEARRAY,
             TypeKind.VARIABLEARRAY, TypeKind.DEPENDENTSIZEDARRAY):
        return "array"
    if k == TypeKind.RECORD:
        return "struct"
    if k == TypeKind.ENUM:
        return "enum"
    if k == TypeKind.VOID:
        return "void"
    if k == TypeKind.BOOL:
        return "bool"
    if k == TypeKind.FLOAT:
        return "float"
    if k in (TypeKind.DOUBLE, TypeKind.LONGDOUBLE):
        return "double"
    if k in (TypeKind.CHAR_S, TypeKind.CHAR_U, TypeKind.SCHAR, TypeKind.UCHAR):
        return "char"
    if k in (TypeKind.SHORT, TypeKind.USHORT, TypeKind.INT, TypeKind.UINT,
             TypeKind.LONG, TypeKind.ULONG, TypeKind.LONGLONG,
             TypeKind.ULONGLONG):
        return "int"
    return "other"


def operator_of(node):
    """Return the operator spelling of a binary / compound-assignment node
    (e.g. '=', '+=', '<=', '&&'). Uses tokens, so it works on every libclang
    version and never confuses '<=' with an assignment."""
    children = list(node.get_children())
    if not children:
        return None
    lhs_end = children[0].extent.end.offset
    for tok in node.get_tokens():
        if tok.extent.start.offset >= lhs_end:
            return tok.spelling
    return None


def unary_operator_of(node):
    """Return (operator, is_prefix) for a unary operator node."""
    toks = [t.spelling for t in node.get_tokens()]
    if not toks:
        return None, None
    if toks[0] in ("++", "--", "-", "+", "!", "~", "&", "*"):
        return toks[0], True
    if toks[-1] in ("++", "--"):
        return toks[-1], False
    return None, None


def is_assignment(node):
    """True only for real assignments ('=', '+=', ...), never for '<=' etc."""
    if node.kind == CursorKind.COMPOUND_ASSIGNMENT_OPERATOR:
        return True
    if node.kind == CursorKind.BINARY_OPERATOR:
        return operator_of(node) in ASSIGNMENT_OPERATORS
    return False


# --------------------------------------------------------------------------
# Extractor
# --------------------------------------------------------------------------

class _Extractor:
    def __init__(self, path, tu, source_bytes):
        self.path = path
        self.abs_path = os.path.abspath(path)
        self.tu = tu
        self.src = source_bytes
        self.result = {
            "schema_version": SCHEMA_VERSION,
            "file": path,
            "language": "c",
            "parse_ok": True,
            "diagnostics": [],
            "functions": [],
            "globals": [],
            "types": [],
        }
        # decl location key -> variable record (to attach uses)
        self._vars_by_decl = {}
        self._counter = {}

    # ---- location / text --------------------------------------------------

    def _in_main_file(self, node):
        f = node.location.file
        return f is not None and os.path.abspath(f.name) == self.abs_path

    @staticmethod
    def _loc(extent):
        s, e = extent.start, extent.end
        return {"start_line": s.line, "start_col": s.column,
                "end_line": e.line, "end_col": e.column}

    def _text(self, node_or_extent):
        ext = getattr(node_or_extent, "extent", node_or_extent)
        try:
            return self.src[ext.start.offset:ext.end.offset].decode(
                "utf-8", errors="replace")
        except Exception:
            return ""

    def _next_id(self, func, kind):
        key = (func, kind)
        self._counter[key] = self._counter.get(key, 0) + 1
        prefix = func or "_global"
        return f"{prefix}.{kind}{self._counter[key]}"

    @staticmethod
    def _decl_key(cursor):
        loc = cursor.location
        return (loc.line, loc.column, cursor.spelling)

    # ---- top level -------------------------------------------------------

    def run(self):
        self._diagnostics()
        for node in self.tu.cursor.get_children():
            if not self._in_main_file(node):
                continue
            if node.kind == CursorKind.FUNCTION_DECL:
                self._function(node)
            elif node.kind == CursorKind.VAR_DECL:
                rec = self._variable(node, scope="global", func=None,
                                     depth=0, parent=None)
                self.result["globals"].append(rec)
            elif node.kind in (CursorKind.STRUCT_DECL, CursorKind.UNION_DECL,
                               CursorKind.ENUM_DECL, CursorKind.TYPEDEF_DECL):
                self._type_decl(node)
        self._finalize_uses()
        return self.result

    def _diagnostics(self):
        names = {0: "ignored", 1: "note", 2: "warning", 3: "error", 4: "fatal"}
        for d in self.tu.diagnostics:
            loc = d.location
            in_file = (loc.file is not None and
                       os.path.abspath(loc.file.name) == self.abs_path)
            self.result["diagnostics"].append({
                "severity": names.get(d.severity, str(d.severity)),
                "message": d.spelling,
                "line": loc.line if in_file else None,
                "col": loc.column if in_file else None,
            })
            if d.severity >= 3 and in_file:
                # Implicit printf/scanf declarations are an error in clang>=16
                # but the tracer adds <stdio.h> itself, so don't count them.
                if "implicit" in d.spelling and "declaration" in d.spelling:
                    continue
                self.result["parse_ok"] = False

    def _type_decl(self, node):
        rec = {
            "kind": node.kind.name.replace("_DECL", "").lower(),
            "name": node.spelling or None,
            "location": self._loc(node.extent),
        }
        if node.kind == CursorKind.TYPEDEF_DECL:
            rec["underlying_type"] = node.underlying_typedef_type.spelling
        elif node.kind in (CursorKind.STRUCT_DECL, CursorKind.UNION_DECL):
            rec["fields"] = [
                {"name": c.spelling, "type": c.type.spelling,
                 "type_category": type_category(c.type)}
                for c in node.get_children() if c.kind == CursorKind.FIELD_DECL]
        elif node.kind == CursorKind.ENUM_DECL:
            rec["values"] = [
                {"name": c.spelling, "value": c.enum_value}
                for c in node.get_children()
                if c.kind == CursorKind.ENUM_CONSTANT_DECL]
        self.result["types"].append(rec)

    # ---- functions -------------------------------------------------------

    def _function(self, node):
        name = node.spelling
        body = next((c for c in node.get_children()
                     if c.kind == CursorKind.COMPOUND_STMT), None)
        fn = {
            "name": name,
            "return_type": node.result_type.spelling,
            "return_type_category": type_category(node.result_type),
            "is_definition": node.is_definition(),
            "signature": node.type.spelling,
            "location": self._loc(node.extent),
            "body_location": self._loc(body.extent) if body else None,
            "parameters": [],
            "locals": [],
            "loops": [],
            "conditionals": [],
            "assignments": [],
            "calls": [],
            "returns": [],
        }
        for i, p in enumerate(node.get_arguments()):
            rec = self._variable(p, scope="parameter", func=name, depth=0,
                                 parent=None)
            rec["index"] = i
            fn["parameters"].append(rec)
        self.result["functions"].append(fn)
        if body is not None:
            self._walk(body, fn, block_depth=1, nest=0, parent=None,
                       for_init_of=None)

    # ---- variables -------------------------------------------------------

    def _variable(self, node, scope, func, depth, parent, loop_var_of=None):
        init = None
        for c in node.get_children():
            if c.kind.is_expression() or c.kind == CursorKind.INIT_LIST_EXPR:
                init = self._text(c)
        rec = {
            "name": node.spelling,
            "type": node.type.spelling,
            "type_category": type_category(node.type),
            "scope": scope,               # global | parameter | local
            "function": func,
            "block_depth": depth,         # 0 = params/globals, 1 = function body
            "enclosing": parent,          # id of innermost loop/conditional
            "is_loop_var": loop_var_of is not None,
            "loop": loop_var_of,
            "has_initializer": init is not None,
            "initializer": init,
            "location": self._loc(node.extent),
            "uses": [],                   # filled in by _finalize_uses
        }
        self._vars_by_decl[self._decl_key(node)] = rec
        return rec

    def _finalize_uses(self):
        """Record every line where each variable is read or written."""
        assigned_lines = {}  # decl key -> {(line, col): "write"|"read_write"}
        for node in self.tu.cursor.walk_preorder():
            if not self._in_main_file(node):
                continue
            if is_assignment(node) or (
                    node.kind == CursorKind.UNARY_OPERATOR and
                    unary_operator_of(node)[0] in ("++", "--")):
                kids = list(node.get_children())
                tgt = kids[0] if kids else None
                while tgt is not None and tgt.kind == CursorKind.UNEXPOSED_EXPR:
                    nxt = list(tgt.get_children())
                    tgt = nxt[0] if nxt else None
                if tgt is not None and tgt.kind == CursorKind.DECL_REF_EXPR \
                        and tgt.referenced is not None:
                    k = self._decl_key(tgt.referenced)
                    plain = (node.kind == CursorKind.BINARY_OPERATOR and
                             operator_of(node) == "=")
                    assigned_lines.setdefault(k, {})[
                        (tgt.location.line, tgt.location.column)] = \
                        "write" if plain else "read_write"
        for node in self.tu.cursor.walk_preorder():
            if node.kind != CursorKind.DECL_REF_EXPR or \
                    not self._in_main_file(node):
                continue
            ref = node.referenced
            if ref is None:
                continue
            rec = self._vars_by_decl.get(self._decl_key(ref))
            if rec is None:
                continue
            pos = (node.location.line, node.location.column)
            access = assigned_lines.get(self._decl_key(ref), {}).get(pos,
                                                                     "read")
            rec["uses"].append({"line": pos[0], "col": pos[1],
                                "access": access})

    # ---- statements ------------------------------------------------------

    def _walk(self, node, fn, block_depth, nest, parent, for_init_of):
        """Recursive visit inside a function body."""
        fname = fn["name"]
        for child in node.get_children():
            if not self._in_main_file(child):
                continue
            k = child.kind

            if k == CursorKind.COMPOUND_STMT:
                self._walk(child, fn, block_depth + 1, nest, parent, None)

            elif k == CursorKind.DECL_STMT:
                for d in child.get_children():
                    if d.kind == CursorKind.VAR_DECL:
                        fn["locals"].append(self._variable(
                            d, scope="local", func=fname, depth=block_depth,
                            parent=parent, loop_var_of=for_init_of))
                    self._walk(d, fn, block_depth, nest, parent, None)

            elif k in _LOOP_KINDS:
                self._loop(child, fn, block_depth, nest, parent)

            elif k in (CursorKind.IF_STMT, CursorKind.SWITCH_STMT):
                self._conditional(child, fn, block_depth, nest, parent)

            elif k == CursorKind.CONDITIONAL_OPERATOR:
                kids = list(child.get_children())
                cid = self._next_id(fname, "cond")
                fn["conditionals"].append({
                    "id": cid, "kind": "ternary",
                    "condition": self._text(kids[0]) if kids else "",
                    "has_else": True, "is_else_if": False,
                    "nesting_depth": nest + 1, "parent": parent,
                    "location": self._loc(child.extent),
                })
                self._walk(child, fn, block_depth, nest + 1, cid, None)

            else:
                self._expression_or_stmt(child, fn, parent)
                self._walk(child, fn, block_depth, nest, parent, None)

    def _expression_or_stmt(self, node, fn, parent):
        k = node.kind
        if is_assignment(node):
            kids = list(node.get_children())
            fn["assignments"].append({
                "target": self._text(kids[0]) if kids else "",
                "target_type_category": type_category(kids[0].type)
                if kids else "other",
                "operator": operator_of(node),
                "value": self._text(kids[1]) if len(kids) > 1 else "",
                "kind": "compound" if k ==
                CursorKind.COMPOUND_ASSIGNMENT_OPERATOR else "assign",
                "enclosing": parent,
                "location": self._loc(node.extent),
                "text": self._text(node),
            })
        elif k == CursorKind.UNARY_OPERATOR:
            op, prefix = unary_operator_of(node)
            if op in ("++", "--"):
                kids = list(node.get_children())
                fn["assignments"].append({
                    "target": self._text(kids[0]) if kids else "",
                    "target_type_category": type_category(kids[0].type)
                    if kids else "other",
                    "operator": op,
                    "value": None,
                    "kind": ("increment" if op == "++" else "decrement"),
                    "prefix": prefix,
                    "enclosing": parent,
                    "location": self._loc(node.extent),
                    "text": self._text(node),
                })
        elif k == CursorKind.CALL_EXPR:
            fn["calls"].append({
                "callee": node.spelling,
                "arguments": [self._text(a) for a in node.get_arguments()],
                "return_type": node.type.spelling,
                "enclosing": parent,
                "location": self._loc(node.extent),
            })
        elif k == CursorKind.RETURN_STMT:
            kids = list(node.get_children())
            fn["returns"].append({
                "value": self._text(kids[0]) if kids else None,
                "value_type_category": type_category(kids[0].type)
                if kids else "void",
                "enclosing": parent,
                "location": self._loc(node.extent),
            })

    def _for_header(self, node):
        """Split 'for (init; cond; inc)' into its three parts using tokens,
        because libclang drops empty parts from get_children(). Returns the
        exact source text of each part (None when a part is empty)."""
        spans, cur, depth, started = [[None, None] for _ in range(3)], 0, 0, False
        for tok in node.get_tokens():
            s = tok.spelling
            if not started:
                if s == "(":
                    started, depth = True, 1
                continue
            if s == "(":
                depth += 1
            elif s == ")":
                depth -= 1
                if depth == 0:
                    break
            elif s == ";" and depth == 1:
                cur += 1
                continue
            if cur < 3:
                if spans[cur][0] is None:
                    spans[cur][0] = tok.extent.start.offset
                spans[cur][1] = tok.extent.end.offset
        out = []
        for a, b in spans:
            out.append(None if a is None else
                       self.src[a:b].decode("utf-8", errors="replace"))
        return out

    def _loop(self, node, fn, block_depth, nest, parent):
        fname = fn["name"]
        kind = _LOOP_KINDS[node.kind]
        lid = self._next_id(fname, "loop")
        kids = list(node.get_children())
        body = kids[0] if kind == "do_while" else (kids[-1] if kids else None)
        rec = {
            "id": lid, "kind": kind,
            "init": None, "condition": None, "increment": None,
            "loop_variables": [],
            "nesting_depth": nest + 1, "parent": parent,
            "location": self._loc(node.extent),
            "body_location": self._loc(body.extent) if body else None,
        }
        if kind == "for":
            rec["init"], rec["condition"], rec["increment"] = \
                self._for_header(node)
        elif kind == "while" and kids:
            rec["condition"] = self._text(kids[0])
        elif kind == "do_while" and len(kids) > 1:
            rec["condition"] = self._text(kids[1])
        fn["loops"].append(rec)

        n_locals_before = len(fn["locals"])
        for child in kids:
            if child is body:
                if child.kind == CursorKind.COMPOUND_STMT:
                    self._walk(child, fn, block_depth + 1, nest + 1, lid, None)
                else:  # single-statement body without braces
                    self._walk_single(child, fn, block_depth + 1, nest + 1,
                                      lid)
            elif child.kind == CursorKind.DECL_STMT:  # for (int i = 0; ...)
                for d in child.get_children():
                    if d.kind == CursorKind.VAR_DECL:
                        fn["locals"].append(self._variable(
                            d, scope="local", func=fname,
                            depth=block_depth + 1, parent=lid,
                            loop_var_of=lid))
            else:  # condition / increment / init expression
                self._expression_or_stmt(child, fn, lid)
                self._walk(child, fn, block_depth, nest + 1, lid, None)

        # loop variables: declared in the header, or assigned in the increment
        names = [v["name"] for v in fn["locals"][n_locals_before:]
                 if v.get("loop") == lid]
        if kind == "for" and rec["increment"] and body is not None:
            body_start = (body.extent.start.line, body.extent.start.column)
            for a in fn["assignments"]:
                pos = (a["location"]["start_line"], a["location"]["start_col"])
                if a["enclosing"] == lid and pos < body_start and \
                        a["target"] not in names:
                    names.append(a["target"])
        rec["loop_variables"] = names

    def _walk_single(self, stmt, fn, block_depth, nest, parent):
        """Visit a lone statement (body of an if/loop written without braces)."""
        class _Wrap:
            def __init__(self, c):
                self._c = c

            def get_children(self):
                return [self._c]
        self._walk(_Wrap(stmt), fn, block_depth, nest, parent, None)

    def _conditional(self, node, fn, block_depth, nest, parent,
                     is_else_if=False):
        fname = fn["name"]
        kids = list(node.get_children())
        cid = self._next_id(fname, "cond")
        if node.kind == CursorKind.SWITCH_STMT:
            body = kids[-1] if kids else None
            cases = []
            if body is not None:
                for n in body.walk_preorder():
                    if n.kind == CursorKind.CASE_STMT:
                        ck = list(n.get_children())
                        cases.append(self._text(ck[0]) if ck else "")
                    elif n.kind == CursorKind.DEFAULT_STMT:
                        cases.append("default")
            fn["conditionals"].append({
                "id": cid, "kind": "switch",
                "condition": self._text(kids[0]) if kids else "",
                "cases": cases, "has_else": "default" in cases,
                "is_else_if": False,
                "nesting_depth": nest + 1, "parent": parent,
                "location": self._loc(node.extent),
            })
            for c in kids:
                if c is body:
                    self._walk(c, fn, block_depth + 1, nest + 1, cid, None)
                else:
                    self._expression_or_stmt(c, fn, cid)
                    self._walk(c, fn, block_depth, nest + 1, cid, None)
            return

        # IF_STMT children: condition, then-branch, [else-branch]
        cond = kids[0] if kids else None
        then_b = kids[1] if len(kids) > 1 else None
        else_b = kids[2] if len(kids) > 2 else None
        fn["conditionals"].append({
            "id": cid, "kind": "if",
            "condition": self._text(cond) if cond else "",
            "has_else": else_b is not None,
            "is_else_if": is_else_if,
            "nesting_depth": nest + 1, "parent": parent,
            "location": self._loc(node.extent),
            "then_location": self._loc(then_b.extent) if then_b else None,
            "else_location": self._loc(else_b.extent) if else_b else None,
        })
        if cond is not None:
            self._expression_or_stmt(cond, fn, cid)
            self._walk(cond, fn, block_depth, nest + 1, cid, None)
        for branch in (then_b, else_b):
            if branch is None:
                continue
            if branch.kind == CursorKind.IF_STMT and branch is else_b:
                # 'else if' chain: same nesting level as this if
                self._conditional(branch, fn, block_depth, nest, parent,
                                  is_else_if=True)
            elif branch.kind == CursorKind.COMPOUND_STMT:
                self._walk(branch, fn, block_depth + 1, nest + 1, cid, None)
            else:
                self._walk_single(branch, fn, block_depth + 1, nest + 1, cid)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def extract_ast(path, clang_args=None):
    """Parse a C file and return its structure as a JSON-ready dict."""
    if not setup_libclang(verbose=False):
        raise RuntimeError("libclang not found (set LIBCLANG_PATH)")
    args = clang_args if clang_args is not None else ["-std=c11"]
    tu = Index.create().parse(
        path, args=args,
        options=TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD)
    with open(path, "rb") as f:
        src = f.read()
    return _Extractor(path, tu, src).run()


def write_ast_json(path, out_path, clang_args=None):
    """Extract `path` and save the JSON to `out_path`. Returns the dict."""
    data = extract_ast(path, clang_args)
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    return data


def summarize(data):
    """One-line-per-function human summary (handy for logs)."""
    lines = [f"AST summary for {data['file']} "
             f"(parse_ok={data['parse_ok']}):"]
    for fn in data["functions"]:
        if not fn["is_definition"]:
            continue
        lines.append(
            f"  {fn['name']}: {len(fn['parameters'])} params, "
            f"{len(fn['locals'])} locals, {len(fn['loops'])} loops, "
            f"{len(fn['conditionals'])} conditionals, "
            f"{len(fn['assignments'])} assignments, "
            f"{len(fn['calls'])} calls, {len(fn['returns'])} returns")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Extract C AST to JSON.")
    ap.add_argument("files", nargs="+", help="C source files")
    ap.add_argument("-o", "--output",
                    help="output JSON file (single input only)")
    ap.add_argument("--outdir", help="write <name>.ast.json files here")
    ap.add_argument("--std", default="c11", help="C standard (default c11)")
    a = ap.parse_args(argv)

    if not setup_libclang():
        return 1
    args = [f"-std={a.std}"]
    if a.output and len(a.files) != 1:
        ap.error("-o works with one input file; use --outdir for several")
    for path in a.files:
        data = extract_ast(path, args)
        if a.output or a.outdir:
            out = a.output or os.path.join(
                a.outdir, os.path.splitext(os.path.basename(path))[0]
                + ".ast.json")
            if a.outdir:
                os.makedirs(a.outdir, exist_ok=True)
            with open(out, "w") as f:
                json.dump(data, f, indent=2)
            print(summarize(data))
            print(f"  -> wrote {out}")
        else:
            print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
