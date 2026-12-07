"""Optional Numba acceleration; NumPy remains the reference fallback."""
from contextlib import contextmanager

try:
    import numba
    HAVE_NUMBA = not numba.config.DISABLE_JIT
except ImportError:
    numba = None
    HAVE_NUMBA = False

if HAVE_NUMBA:
    import functools
    import hashlib
    import inspect
    import threading
    from pathlib import Path
    import types

    def _compile(function, parallel):
        # Numba does not track changes in called helpers. Bind each caller's
        # cache key to its whole module plus this shim, and distinguish the
        # serial and parallel twins of the same source function.
        try:
            source = Path(inspect.getsourcefile(function)).read_bytes()
            source += Path(__file__).read_bytes()
        except (OSError, TypeError):
            return numba.njit(nogil=True, parallel=parallel, cache=False)(function)
        token = hashlib.sha256(source).hexdigest()[:16]
        suffix = f"__pldsc_{token}_{int(parallel)}"
        clone = types.FunctionType(function.__code__, function.__globals__,
                                   function.__name__ + suffix, function.__defaults__,
                                   function.__closure__)
        clone.__qualname__ = function.__qualname__ + suffix
        clone.__module__ = function.__module__
        clone.__kwdefaults__ = function.__kwdefaults__
        return numba.njit(nogil=True, parallel=parallel, cache=True)(clone)

    def _jit(function):
        return _compile(function, False)

    def _jit_parallel(function):
        kernel = _compile(function, True)

        # Numba's fallback workqueue layer (all a macOS pip wheel gets) aborts
        # the process when two Python threads launch parallel kernels at once,
        # so launches are serialised there, as in LDpred3.
        @functools.wraps(function)
        def launch(*args):
            if _serialise_parallel_launch():
                with _launch_lock:
                    return kernel(*args)
            return kernel(*args)
        return launch

    _launch_lock = threading.Lock()

    def _serialise_parallel_launch():
        """True on ``workqueue``, and before the first launch fixes the layer."""
        try:
            return numba.threading_layer() == "workqueue"
        except ValueError:
            return True

    prange = numba.prange
else:
    def _jit(function):
        return function

    _jit_parallel = _jit
    prange = range


@contextmanager
def _pinned_threads(ncores):
    """Yield the worker count and restore Numba's mask after a parallel launch."""
    if not HAVE_NUMBA or ncores <= 1:
        yield 1
        return
    active = min(ncores, numba.config.NUMBA_NUM_THREADS)
    previous = numba.get_num_threads()
    numba.set_num_threads(active)
    try:
        yield active
    finally:
        numba.set_num_threads(previous)
