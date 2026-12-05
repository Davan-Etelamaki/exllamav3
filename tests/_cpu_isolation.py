"""CPU-only collection isolation shared by the loop test lanes.

Two engine modules, exllamav3.modules.block_sparse_mlp_cpu and
exllamav3.modules.sparse_head, reach the compiled CUDA extension through
their import chains, and that extension cannot be built while every device is
hidden (CUDA_VISIBLE_DEVICES=""). The loop lanes import only pure-torch files
from the exllamav3 tree, so this helper registers the exllamav3 package
hierarchy as namespace facades bound to the source tree and stubs those two
leaf modules: no package __init__ runs at collection time, so a lane never
pulls the extension in just to import its own files, and the session fixture
in tests/conftest.py that sets per-test expert/token statistics directories
finds the two stubs instead of importing the real modules.

The facades are not inert placeholders. On the first attribute access a
placeholder cannot answer, the real __init__ (or leaf module) source is
executed in place, so a suite collected in the same process afterwards sees
exactly the package surface it would see on its own, re-exports such as
exllamav3.modules.Module or exllamav3.model.Config included. Attributes a
fixture already set on a stub (its *_STATS_DIR overrides) survive that
materialization. Nothing materializes unless asked, so lanes that never touch
the extension never build it.
"""

import os
import sys
import types

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_PACKAGES = ("exllamav3", "exllamav3.modules", "exllamav3.model")
_LEAVES = ("exllamav3.modules.block_sparse_mlp_cpu", "exllamav3.modules.sparse_head")

_FACADE = "_exl_cpu_facade"
_DONE = "_exl_cpu_materialized"
_STARTED = "_exl_cpu_exec_started"
_doing = set()


class _LazyPath(list):
    """__path__ that materializes its package before the finder walks it.

    The library's circular imports are written for a package whose parent
    __init__ has already run, so the first time anything is imported through a
    facade the package's own __init__ runs at that moment too. If the init has
    been deferred behind its parent it completes here; if it is already
    executing on the stack it is left alone, and the child import proceeds
    against the partially built module exactly as in a normal import.
    """

    def __init__(self, mod: types.ModuleType, real: str):
        super().__init__([real])
        self._mod = mod
        self._real = real

    def __iter__(self):
        _materialize(self._mod, reentrant=True)
        return iter([self._real])


def _facade(name: str, package: bool) -> types.ModuleType:
    mod = types.ModuleType(name)
    base = os.path.join(_REPO, *name.split("."))
    mod.__package__ = name if package else name.rpartition(".")[0]
    if package:
        mod.__path__ = _LazyPath(mod, base)
        mod.__file__ = os.path.join(base, "__init__.py")
    else:
        mod.__file__ = base + ".py"
    setattr(mod, _FACADE, True)
    mod.__getattr__ = _make_getattr(mod)
    return mod


def _make_getattr(mod: types.ModuleType):
    def __getattr__(attr: str):
        if attr.startswith("__") and attr.endswith("__"):
            # Protocol/introspection probes (__wrapped__, __origin__, ...) must
            # not pull the real source in; the placeholder answers them itself.
            raise AttributeError(attr)
        _materialize(mod)
        try:
            return mod.__dict__[attr]
        except KeyError:
            raise AttributeError(
                f"module {mod.__name__!r} has no attribute {attr!r}") from None
    return __getattr__


def _materialize(mod: types.ModuleType, reentrant: bool = False) -> None:
    if _DONE in mod.__dict__:
        return
    if mod.__name__ in _doing:
        if reentrant and _STARTED not in mod.__dict__:
            # The outer frame deferred this module behind its parent; run the
            # deferred source now so the import that is walking __path__ sees
            # the attributes the real __init__ binds first.
            pass
        elif reentrant:
            # The real __init__ is executing on the stack; the caller proceeds
            # against the partially built module, as in a circular import.
            return
        else:
            # The attribute is simply not bound yet; the import machinery
            # resolves it through the module's __path__ instead of this
            # fallback.
            raise AttributeError(mod.__name__)
    _doing.add(mod.__name__)
    try:
        parent_name = mod.__name__.rpartition(".")[0]
        if parent_name:
            # The library's import graph is written for a package whose parent
            # __init__ has already run; materialize the parent first so the
            # real sources execute in that same order. A parent that is itself
            # mid-execution cannot be materialized again, and the child's own
            # source stands on its own.
            parent = sys.modules.get(parent_name)
            if (parent is not None and _FACADE in parent.__dict__
                    and _DONE not in parent.__dict__):
                try:
                    _materialize(parent)
                except AttributeError:
                    pass
        if _DONE in mod.__dict__:
            # The parent's own __init__ materialized this module on the way.
            return
        with open(mod.__file__, encoding="utf-8") as fh:
            source = fh.read()
        # Anything set on the placeholder before the real source runs (a
        # session fixture's statistics-directory overrides, submodules already
        # imported through the facade) must outrank the module's own defaults.
        overrides = {k: v for k, v in mod.__dict__.items()
                     if not k.startswith("__")
                     and k not in (_FACADE, _DONE, _STARTED)}
        mod.__dict__[_STARTED] = True
        exec(compile(source, mod.__file__, "exec"), mod.__dict__)
        mod.__dict__.update(overrides)
        mod.__dict__[_DONE] = True
        mod.__dict__.pop("__getattr__", None)
    finally:
        _doing.discard(mod.__name__)


def install() -> None:
    for name in _PACKAGES:
        if name not in sys.modules or _FACADE in sys.modules[name].__dict__:
            mod = _facade(name, package=True)
            sys.modules[name] = mod
            parent, _, leaf = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], leaf, mod)
    for name in _LEAVES:
        if name not in sys.modules:
            mod = _facade(name, package=False)
            sys.modules[name] = mod
            setattr(sys.modules[name.rpartition(".")[0]], name.rpartition(".")[2], mod)