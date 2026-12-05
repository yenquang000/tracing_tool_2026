"""Phase 5 instrumentation: wraps expressions IN PLACE (byte-offset edits).

Unlike inserting printf lines after a statement, this never adds lines, never
changes which statement an `if`/loop controls, and evaluates every expression
exactly once."""
from clang.cindex import CursorKind, Index, TranslationUnit

import ast_extractor
from ast_extractor import (is_assignment, operator_of, unary_operator_of,
                           type_category)

K = CursorKind
SCALAR = {"int", "char", "float", "double", "bool"}
PARSE_ARGS = ["-std=gnu11", "-include", "stdio.h", "-include", "assert.h"]


def _q(s):
    """A C string literal for s."""
    return '"' + " ".join(s.split()).replace("\\", "\\\\").replace('"', '\\"') + '"'


class _Instrumenter:
    def __init__(self, path):
        if not ast_extractor.setup_libclang(verbose=False):
            raise RuntimeError("libclang not found (set LIBCLANG_PATH)")
        with open(path, "rb") as f:
            self.src = f.read()
        self.path = str(path)
        self.tu = Index.create().parse(
            self.path, args=PARSE_ARGS,
            options=TranslationUnit.PARSE_DETAILED_PROCESSING_RECORD)
        self.edits = []          # (offset, is_open, nesting, text)
        self.untraced = []
        self.n = 0

    def text(self, node):
        e = node.extent
        return self.src[e.start.offset:e.end.offset].decode("utf-8", "replace")

    def span(self, node):
        e = node.extent
        return e.start.offset, e.end.offset

    def wrap(self, node, before, after, level):
        a, b = self.span(node)
        # same offset: outer prefixes first, inner suffixes first
        self.edits.append((a, 1, level, before))
        self.edits.append((b, 0, -level, after))

    def insert(self, offset, text, level=0):
        self.edits.append((offset, 1, level, text))

    def site(self, node, func, var, kind, header=False):
        return (f"P5_SITE({node.location.line},{node.location.column},"
                f"{_q(func)},{_q(var) if var is not None else '0'},"
                f"{_q(kind)},{int(header)})")

    def skip(self, node, why):
        self.untraced.append({"line": node.location.line,
                              "text": self.text(node)[:80], "reason": why})

    def usable(self, node, must_contain=""):
        """False for code produced by a macro (offsets cannot be edited)."""
        a, b = self.span(node)
        f = node.location.file
        if f is None or f.name != self.path or b <= a or must_contain not in self.text(node):
            self.skip(node, "inside a macro expansion")
            return False
        return True

    def run(self):
        for node in self.tu.cursor.get_children():
            f = node.location.file
            if f is None or f.name != self.path:
                continue
            if node.kind == K.FUNCTION_DECL and node.is_definition():
                self.function(node)
        out, last = [], 0
        for off, _, _, text in sorted(self.edits, key=lambda e: e[:3]):
            out.append(self.src[last:off])
            out.append(text.encode())
            last = off
        out.append(self.src[last:])
        return b"".join(out)

    def function(self, node):
        name = node.spelling
        body = next((c for c in node.get_children() if c.kind == K.COMPOUND_STMT), None)
        if body is None or not self.usable(body, "{"):
            return
        line = body.extent.start.line
        code = (f" __attribute__((cleanup(p5_leave))) p5_frame p5_fr = "
                f"p5_enter({_q(name)},{line});")
        for p in node.get_arguments():
            if p.spelling and type_category(p.type) in SCALAR:
                code += (f" P5_VAL(P5_SITE({line},0,{_q(name)},{_q(p.spelling)},"
                         f"\"param\",0), {p.spelling});")
        self.insert(body.extent.start.offset + 1, code)
        result = node.result_type
        for child in body.get_children():
            self.visit(child, name, result, 1, False)

    def condition(self, node, func, label):
        if node.kind.is_expression() and self.usable(node):
            self.wrap(node, f"p5_cond({self.site(node, func, self.text(node), label)}, !!(",
                      "))", 0)

    def visit(self, node, func, result, level, header):
        k = node.kind
        kids = list(node.get_children())
        nxt = level + 2

        if k in (K.IF_STMT, K.WHILE_STMT) and kids:
            self.condition(kids[0], func, "branch" if k == K.IF_STMT else "loop_test")
        elif k == K.DO_STMT and len(kids) > 1:
            self.condition(kids[1], func, "loop_test")
        elif k == K.SWITCH_STMT and kids and self.usable(kids[0]):
            site = self.site(kids[0], func, self.text(kids[0]), "switch")
            self.wrap(kids[0], "__extension__({ __auto_type p5_s = (",
                      f"); P5_VAL({site}, p5_s); p5_s; }})", 0)
        elif k == K.FOR_STMT:
            self.for_loop(node, kids, func, result, nxt)
            return
        elif k == K.VAR_DECL:
            self.declaration(node, kids, func, level, header)
        elif k == K.RETURN_STMT:
            self.ret(node, kids, func, result, level)
        elif is_assignment(node):
            self.assignment(node, kids, func, level, header)
        elif k == K.UNARY_OPERATOR and unary_operator_of(node)[0] in ("++", "--"):
            self.step(node, kids, func, level, header)

        # never instrument unevaluated or constant-only contexts
        if k == K.CASE_STMT:
            kids = kids[1:]
        if self.text(node).startswith(("sizeof", "_Alignof", "_Static_assert")):
            return
        if k == K.VAR_DECL and self.is_static(node):
            return
        for c in kids:
            self.visit(c, func, result, nxt, header)

    def for_loop(self, node, kids, func, result, level):
        """libclang omits empty header parts, so find the two ';' by token."""
        depth, semis, close, started = 0, [], None, False
        for tok in node.get_tokens():
            s = tok.spelling
            if s == "(":
                depth, started = depth + 1, True
            elif s == ")":
                depth -= 1
                if started and depth == 0:
                    close = tok.extent.start.offset
                    break
            elif s == ";" and depth == 1:
                semis.append(tok.extent.start.offset)
        for c in kids:
            a = c.extent.start.offset
            in_header = close is not None and a < close
            # the condition is whatever sits between the two ';'
            if (c.kind.is_expression() and len(semis) == 2
                    and semis[0] < a < semis[1]):
                self.condition(c, func, "loop_test")
            self.visit(c, func, result, level, in_header)

    @staticmethod
    def is_static(node):
        toks = []
        for t in node.get_tokens():
            if t.spelling in ("=", ";"):
                break
            toks.append(t.spelling)
        return "static" in toks

    def declaration(self, node, kids, func, level, header):
        exprs = [c for c in kids if c.kind.is_expression()]
        if not exprs or type_category(node.type) not in SCALAR | {"enum"}:
            return
        init = exprs[-1]
        if self.is_static(node) or init.kind == K.INIT_LIST_EXPR or not self.usable(init):
            return
        if "=" not in self.text(node):
            return
        self.n += 1
        t = f"p5_d{self.n}"
        site = self.site(node, func, node.spelling, "decl", header)
        self.wrap(init, f"__extension__({{ __typeof__({node.spelling}) {t} = (",
                  f"); P5_VAL({site}, {t}); {t}; }})", level)

    def assignment(self, node, kids, func, level, header):
        if len(kids) < 2 or not self.usable(node, operator_of(node) or "="):
            return
        self.n += 1
        t = f"p5_a{self.n}"
        site = self.site(node, func, self.text(kids[0]), "assign", header)
        self.wrap(node, f"__extension__({{ __auto_type {t} = (",
                  f"); P5_VAL({site}, {t}); {t}; }})", level)

    def step(self, node, kids, func, level, header):
        op, prefix = unary_operator_of(node)
        if not kids or not self.usable(node, op):
            return
        if type_category(kids[0].type) not in SCALAR:
            return
        self.n += 1
        t = f"p5_s{self.n}"
        site = self.site(node, func, self.text(kids[0]), "assign", header)
        # postfix yields the OLD value, so the new one is computed from it
        new = t if prefix else f"(__typeof__({t}))({t} {op[0]} 1)"
        self.wrap(node, f"__extension__({{ __auto_type {t} = (",
                  f"); P5_VAL({site}, {new}); {t}; }})", level)

    def ret(self, node, kids, func, result, level):
        if not self.usable(node, "return"):
            return
        site = self.site(node, func, None, "return")
        if not kids:
            self.insert(node.extent.start.offset + len("return"), f" p5_none({site})")
            return
        self.n += 1
        t = f"p5_r{self.n}"
        # convert to the declared return type before logging
        if type_category(result) in SCALAR:
            decl = f"{result.spelling} {t}"
        else:
            decl = f"__auto_type {t}"
        self.wrap(kids[0], f"__extension__({{ {decl} = (",
                  f"); P5_VAL({site}, {t}); {t}; }})", level)


def instrument(path, out_path):
    """Write the traced copy of `path`. Returns the list of untraced spots."""
    ins = _Instrumenter(path)
    data = ins.run()
    with open(out_path, "wb") as f:
        f.write(data)
    return ins.untraced
