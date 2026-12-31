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
        self.uploads = set()  # names that hold an uploaded file, not text

    def upload(self, n):
        if isinstance(n, ast.Name):
            return n.id in self.uploads
        if isinstance(n, ast.Attribute):
            return n.attr in ("files", "FILES") or n.attr in ("get", "getlist", "values") and self.upload(n.value)
        return isinstance(n, (ast.Subscript, ast.Call)) and self.upload(n.value if isinstance(n, ast.Subscript) else n.func)

    def source(self, n, taint):
        """The lines request input reaches n from; empty when it can't."""
        if isinstance(n, ast.Name):
            return taint.get(n.id, set())
        if isinstance(n, ast.Attribute):
            if n.attr in REQUEST and ast.unparse(n.value).split(".")[-1] == "request":
                return {n.lineno}
            # user.avatar isn't the input, and Path(name).name has no folder left
            return self.source(n.value, taint) if n.attr == "filename" or n.attr == "name" and self.upload(n.value) else set()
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
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return self.source(n.elt, self.inside(n, taint))
        return set().union(*(self.source(c, taint) for c in ast.iter_child_nodes(n)))

    def inside(self, comp, taint):
        """What holds inside a comprehension, which has names of its own."""
        taint = dict(taint)
        for g in comp.generators:
            self.bind(g.target, g.iter, taint)
        return taint

    def bind(self, target, value, taint):
        src = self.source(value, taint) if value else set()
        for n in ast.walk(target):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                taint.pop(n.id, None)
                self.uploads.discard(n.id)
                if src:
                    taint[n.id] = src | set(range(value.lineno, value.end_lineno + 1))
                    if self.upload(value):
                        self.uploads.add(n.id)

    def expr(self, n, taint):
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            taint = self.inside(n, taint)
        elif isinstance(n, ast.Lambda):
            taint = {k: v for k, v in taint.items() if k not in {a.arg for a in ast.walk(n.args) if isinstance(a, ast.arg)}}
        for c in ast.iter_child_nodes(n):
            if isinstance(n, ast.Attribute) and n.attr in ("name", "stem", "suffix") and isinstance(c, ast.Call) and ast.unparse(c.func) in PATH:
                for a in c.args:  # Path(name).suffix opens nothing
                    self.expr(a, taint)
            else:
                self.expr(c, taint)
        if isinstance(n, ast.NamedExpr):
            self.bind(n.target, n.value, taint)
        else:
            src = set()
            if isinstance(n, ast.Call):
                name = ast.unparse(n.func)
                if name in OPEN:
                    src = set().union(*(self.source(a, taint) for a in n.args[:1] + [
                        k.value for k in n.keywords if k.arg in ("file", "path_or_file", "filename_or_fp")]))
                elif name in PATH:
                    src = self.source(n, taint)
                elif isinstance(n.func, ast.Attribute) and n.func.attr in ON_PATH and not self.upload(n.func.value):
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
            blocks += [c.body for c in getattr(s, "cases", [])]
            for c in ast.iter_child_nodes(s):
                if isinstance(c, ast.expr):
                    self.expr(c, taint)
                elif isinstance(c, ast.withitem):
                    self.expr(c.context_expr, taint)
                    if c.optional_vars:
                        self.bind(c.optional_vars, None, taint)
            if isinstance(s, (ast.For, ast.AsyncFor)):
                self.bind(s.target, s.iter, taint)
            elif isinstance(s, ast.AugAssign):
                if isinstance(s.target, ast.Name) and self.source(s.value, taint):
                    taint[s.target.id] = taint.get(s.target.id, set()) | self.source(s.value, taint) | {s.lineno}
            elif isinstance(s, (ast.Assign, ast.AnnAssign)) and s.value:
                for t in getattr(s, "targets", None) or [s.target]:
                    if isinstance(t, ast.Tuple) and isinstance(s.value, ast.Tuple) and len(t.elts) == len(s.value.elts):
                        before = dict(taint)  # a, b = b, a
                        for x, v in zip(t.elts, s.value.elts):
                            now = dict(before)
                            self.bind(x, v, now)
                            for n in ast.walk(x):
                                if isinstance(n, ast.Name):
                                    taint.pop(n.id, None)
                                    taint.update({n.id: now[n.id]} if n.id in now else {})
                    else:
                        self.bind(t, s.value, taint)
            if isinstance(s, ast.Try):
                body = dict(taint)
                self.body(s.body, body)
                start, ends = self.either([taint, body]), []  # an except runs after some or all of the try
                for b in [h.body for h in s.handlers] + [s.orelse]:
                    end = dict(body if b is s.orelse else start)
                    self.body(b, end)
                    ends += [] if self.leaves(b) else [end]
                self.body(s.finalbody, self.either([start] + ends))
                taint.clear()
                taint.update(self.either(ends))
            elif blocks:  # a block may not run, unless there is an else: what was true before it can still hold
                always = isinstance(s, (ast.With, ast.AsyncWith)) or isinstance(s, ast.If) and s.orelse
                ends, test = [] if always else [dict(taint)], getattr(s, "test", None)
                if isinstance(s, ast.If) and ends:
                    if isinstance(test, ast.Name):
                        ends[0].pop(test.id, None)  # if name: skipped, so name is empty
                    elif isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.NotIn) and self.leaves(s.body):
                        ends[0].pop(ast.unparse(test.left), None)  # if name not in ALLOWED: abort(404)
                for b in blocks:
                    end = dict(taint)
                    self.body(b, end)
                    ends += [] if self.leaves(b) else [end]
                taint.clear()
                taint.update(self.either(ends))

    @staticmethod
    def leaves(block):
        """Whether what follows the block never runs after it."""
        last = block[-1] if block else None
        return isinstance(last, (ast.Return, ast.Raise)) or isinstance(last, ast.Expr) and isinstance(
            last.value, ast.Call) and ast.unparse(last.value.func) in ("abort", "flask.abort", "sys.exit")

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
