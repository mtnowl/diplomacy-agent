"""Stub for parlai.utils.logging: the no-press code path only logs through it."""
from logging import *  # noqa: F401,F403
from logging import getLogger as _get

_l = _get("parlai")
debug, info, warning, warn, error, critical, exception = (_l.debug, _l.info, _l.warning, _l.warning, _l.error,
                                                           _l.critical, _l.exception)
def success(*a, **k): _l.info(*a, **k)
def report(*a, **k): _l.info(*a, **k)
def log(*a, **k): _l.info(*a, **k)
