"""Minimal pytest stand-in (parametrize, fixture, runner) for environments without pytest."""
import itertools
import sys
import traceback
import inspect


class _Mark:
    @staticmethod
    def parametrize(names, vals, ids=None):
        def deco(f):
            f.__dict__.setdefault("_params", []).append(([n.strip() for n in names.split(",")], list(vals)))
            return f
        return deco


class pytest:  # noqa: N801
    mark = _Mark

    @staticmethod
    def fixture(*args, **kw):
        def deco(f):
            f._is_fixture = True
            return f
        return deco(args[0]) if args and callable(args[0]) else deco


def run_all(ns):
    fixtures = {k: v for k, v in ns.items() if getattr(v, "_is_fixture", False)}
    cache = {}
    def get_fixture(name):
        if name not in cache:
            cache[name] = fixtures[name]()
        return cache[name]
    fails = 0
    for name, f in list(ns.items()):
        if not (name.startswith("test_") and callable(f)):
            continue
        groups = getattr(f, "_params", [])
        combos = [{}]
        for names, vals in groups:
            new = []
            for base in combos:
                for v in vals:
                    vv = v if len(names) > 1 else (v,)
                    d = dict(base); d.update(zip(names, vv)); new.append(d)
            combos = new
        for kw in combos:
            try:
                for a in inspect.signature(f).parameters:
                    if a not in kw:
                        kw[a] = get_fixture(a)
                f(**kw); print("PASS", name, {k: v for k, v in kw.items() if k not in fixtures})
            except Exception:
                fails += 1; print("FAIL", name); traceback.print_exc()
    print("failures:", fails)
    sys.exit(1 if fails else 0)
