"""File paths built from request input in Python: open("uploads/" + request.args["name"])."""
import ast
import warnings

REQUEST = {"args", "form", "values", "files", "json", "data", "cookies", "headers", "GET", "POST", "FILES",
           "query_params", "get_json", "get_data"}
CLEAN = {"secure_filename", "basename", "int", "float", "bool", "len", "UUID"}  # no folder can be left in what they return
OPEN = {"open", "io.open", "send_file", "flask.send_file"}
PATH = {"Path", "pathlib.Path"}
ON_PATH = {"open", "read_text", "read_bytes", "write_text", "write_bytes", "unlink"}


class _Reader:
    """Follows request input through one file, in order. taint: {name: lines that put request input in it}."""

    def __init__(self):
        self.hits = []  # (line, last line, lines the input came from)

    def source(self, n, taint):
        """The lines request input reaches n from; empty when it can't."""
        if isinstance(n, ast.Name):
            return taint.get(n.id, set())
        if isinstance(n, ast.Attribute):
            if n.attr in REQUEST and ast.unparse(n.value).split(".")[-1] == "request":
                return {n.lineno}
            return self.source(n.value, taint) if n.attr in ("filename", "name") else set()  # user.avatar isn't the input
        if isinstance(n, ast.Call):
            name = ast.unparse(n.func).split(".")[-1]
            if name in CLEAN:
                return set()
            on = self.source(n.func.value, taint) if isinstance(n.func, ast.Attribute) else set()
            on = on or self.source(n.func, taint)
            if on or name == "get":  # ALLOWED.get(name) looks a value up
                return on
            return set().union(*(self.source(a, taint) for a in n.args + [k.value for k in n.keywords]))
        if isinstance(n, ast.IfExp):
            return self.source(n.body, taint) | self.source(n.orelse, taint)
        if isinstance(n, ast.Subscript):
            return self.source(n.value, taint)
        if isinstance(n, (ast.Compare, ast.Lambda)):
            return set()
        return set().union(*(self.source(c, taint) for c in ast.iter_child_nodes(n)))

    def bind(self, target, src, taint):
        for n in ast.walk(target):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                taint.pop(n.id, None)
                if src:
                    taint[n.id] = src

    def expr(self, root, taint):
        for n in ast.walk(root):
            if isinstance(n, ast.NamedExpr):
                self.bind(n.target, self.source(n.value, taint), taint)
            elif isinstance(n, ast.comprehension):
                self.bind(n.target, self.source(n.iter, taint), taint)
        for n in ast.walk(root):
            src = set()
            if isinstance(n, ast.Call):
                name = ast.unparse(n.func)
                if name in OPEN:
                    src = set().union(*(self.source(a, taint) for a in n.args[:1] + [
                        k.value for k in n.keywords if k.arg in ("file", "path_or_file", "filename_or_fp")]))
                elif name in PATH:
                    src = self.source(n, taint)
                elif isinstance(n.func, ast.Attribute) and n.func.attr in ON_PATH:
                    src = self.source(n.func.value, taint)
            elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div) and any(
                    isinstance(c, ast.Call) and ast.unparse(c.func) in PATH for c in ast.walk(n.left)):
                src = self.source(n.right, taint)
            if src:
                self.hits.append((n.lineno, n.end_lineno, src))

    def body(self, stmts, taint):
        """Reads the statements in order; taint is changed to what holds after them."""
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                own = {a.arg for a in ast.walk(s.args) if isinstance(a, ast.arg)} if hasattr(s, "args") else set()
                self.body(s.body, {k: v for k, v in taint.items() if k not in own})
                continue
            blocks = [b for b in (getattr(s, f, None) for f in ("body", "orelse", "finalbody")) if b]
            blocks += [h.body for h in getattr(s, "handlers", []) + getattr(s, "cases", [])]
            for c in ast.iter_child_nodes(s):
                if isinstance(c, ast.expr):
                    self.expr(c, taint)
                elif isinstance(c, ast.withitem):
                    self.expr(c.context_expr, taint)
                    if c.optional_vars:
                        self.bind(c.optional_vars, set(), taint)
            if isinstance(s, (ast.For, ast.AsyncFor)):
                self.bind(s.target, self.source(s.iter, taint), taint)
            elif isinstance(s, ast.AugAssign):
                self.bind(s.target, self.source(s.value, taint) | self.source(s.target, taint), taint)
            elif isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value:
                pairs = [(t, s.value) for t in getattr(s, "targets", None) or [s.target]]
                for t, v in pairs:
                    if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) and len(t.elts) == len(v.elts):
                        srcs = [self.source(x, taint) for x in v.elts]
                        for x, src in zip(t.elts, srcs):
                            self.bind(x, src, taint)
                    else:
                        self.bind(t, self.source(v, taint), taint)
            if blocks:  # a block may not run, unless there is an else: what was true before it can still hold
                ends = [] if isinstance(s, (ast.With, ast.AsyncWith)) or isinstance(s, ast.If) and s.orelse else [dict(taint)]
                if isinstance(s, ast.If) and isinstance(s.test, ast.Name) and ends:
                    ends[0].pop(s.test.id, None)  # if name: skipped, so name is empty
                start = dict(taint)
                for b in blocks:
                    ends.append(dict(start))
                    self.body(b, ends[-1])
                    if hasattr(s, "handlers"):  # except, else and finally run after some or all of the try
                        start = self.either([start, ends[-1]])
                taint.clear()
                taint.update(self.either(ends))

    @staticmethod
    def either(ends):
        out = {}
        for end in ends:
            for k, v in end.items():
                out[k] = out.get(k, set()) | v
        return out


def lines(source, added):
    """The added lines that open a path built from request input, or that put the input in one opened further on."""
    try:
        reader = _Reader()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the change's own code, such as "\\d", isn't ours to warn about
            tree = ast.parse(source)
        reader.body(tree.body, {})
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []  # not Python this version can read
    found = set()
    for first, last, src in reader.hits:
        mine = [n for n in range(first, last + 1) if n in added] or sorted(src & set(added))
        if mine:
            found.add(first if first in added else mine[0])
    return sorted(found)
