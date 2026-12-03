"""Process-shared named POSIX semaphore helpers (ctypes, no rebuild, no deps).

These wrap ``libc.sem_open`` / ``sem_wait`` / ``sem_post`` / ``sem_close`` /
``sem_unlink``. POSIX named semaphores are resolved by name in the kernel
namespace (backed by ``/dev/shm/sem.*`` on Linux) and are therefore shared across
independently-spawned processes that open the same name --- exactly the situation
InstantTensor's oversize host-fallback path is in (ranks are sibling vLLM worker
processes, not a forked process tree that inherits handles).

The waiter uses a *blocking* ``sem_wait``, so a waiting rank parks in the kernel
and is woken by a peer's ``sem_post`` --- C++-condition-variable-style wakeup
semantics: no busy-poll and no ``time.sleep`` loop.
"""

import ctypes

_libc = ctypes.CDLL("librt.so.1", use_errno=True)
_POINTER = ctypes.c_void_p

# Linux flags for sem_open.
_O_CREAT = 0o100
_O_EXCL = 0o200
_O_RDWR = 0o2

_ERROR = _POINTER(-1).value

# Name must be at most NAME_MAX-4 and must begin with a leading '/'.
_NAMED_PREFIX = "/instanttensor"
_MAX_SEM_NAME = 200  # well below NAME_MAX; fits our short token names.


def _full_name(name: str) -> str:
    # sem_open requires a leading '/'.
    return name if name.startswith("/") else "/" + name


def _sem_open(name: str, oflag: int, value: int):
    _libc.sem_open.restype = _POINTER
    _libc.sem_open.argtypes = [ctypes.c_char_p, ctypes.c_int,
                               ctypes.c_uint, ctypes.c_uint]
    return _libc.sem_open(_full_name(name).encode("utf-8"), oflag, 0o600, value)


def sem_wait(sem):
    _libc.sem_wait.argtypes = [_POINTER]
    _libc.sem_wait.restype = ctypes.c_int
    return _libc.sem_wait(sem)


def sem_post(sem):
    _libc.sem_post.argtypes = [_POINTER]
    _libc.sem_post.restype = ctypes.c_int
    return _libc.sem_post(sem)


def sem_trywait(sem):
    _libc.sem_trywait.argtypes = [_POINTER]
    _libc.sem_trywait.restype = ctypes.c_int
    return _libc.sem_trywait(sem)


def sem_close(sem):
    _libc.sem_close.argtypes = [_POINTER]
    _libc.sem_close.restype = ctypes.c_int
    return _libc.sem_close(sem)


class NamedSemaphore:
    """A process-shared named POSIX semaphore.

    Used by the oversize host-fallback path as a blocking *wakeup* channel:
      * ``post()`` signals "some rank published a marker / consumed a tensor".
      * ``wait_blocking()`` parks in the kernel until a peer ``post()``s.

    The semaphore is *not* the source of truth for the condition; the monotonic
    marker bytes in the shared block are. A waiter always re-checks the markers
    after ``wait_blocking()`` returns, so a spurious or leftover wakeup is
    harmless and the protocol stays deadlock-free.
    """

    def __init__(self, name: str, *, create: bool = False, value: int = 0):
        if len(name) > _MAX_SEM_NAME:
            raise ValueError(f"semaphore name too long: {name!r}")
        self._name = name
        self._sem = None
        p = _sem_open(name, (_O_CREAT | _O_EXCL | _O_RDWR) if create else _O_RDWR,
                      value)
        if p is None or p == _ERROR:
            raise OSError(f"sem_open({name!r}) failed (errno={ctypes.get_errno()})")
        self._sem = p

    @property
    def name(self) -> str:
        return self._name

    def post(self) -> None:
        if sem_post(self._sem) != 0:
            raise OSError(
                f"sem_post({self._name!r}) failed (errno={ctypes.get_errno()})")

    def trywait(self) -> bool:
        """Non-blocking acquire. Returns True if a pending post was consumed."""
        return sem_trywait(self._sem) == 0

    def wait_blocking(self) -> None:
        """Park in the kernel until a peer posts (or a pending post is consumed).

        Blocking ``sem_wait``; no busy-poll, no sleep loop. The caller re-checks
        its real shared-marker condition after this returns, so returns are always
        correct even on a spurious wakeup.
        """
        sem_wait(self._sem)

    def close(self) -> None:
        if self._sem is not None:
            sem_close(self._sem)
            self._sem = None

    def unlink(self) -> None:
        _libc.sem_unlink.argtypes = [ctypes.c_char_p]
        _libc.sem_unlink.restype = ctypes.c_int
        _libc.sem_unlink(_full_name(self._name).encode("utf-8"))


def unlink_named_semaphore(name: str) -> None:
    """Best-effort removal of a named semaphore (ignore "not found")."""
    _libc.sem_unlink.argtypes = [ctypes.c_char_p]
    _libc.sem_unlink.restype = ctypes.c_int
    _libc.sem_unlink(_full_name(name).encode("utf-8"))


def ensure_named_semaphore(name: str, *, value: int = 0):
    """Open-or-create a named semaphore. Creation is best-effort: whichever rank
    is first wins O_CREAT|O_EXCL; if a peer already created it, opening is
    identical. Exactly one caller creates."""
    try:
        return NamedSemaphore(name, create=True, value=value)
    except OSError:
        return NamedSemaphore(name, create=False)
