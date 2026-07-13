"""Thread-safe stop token for background runs."""
from __future__ import annotations

import signal
from dataclasses import dataclass, field


@dataclass
class StopToken:
    """Encapsulates a stop flag that can be set from a signal handler.

    Replacees the module-level ``_run_stop`` global and ``_request_stop``
    signal handler pattern so that multiple run instances can each have
    their own independent stop state.
    """
    _stopped: bool = field(default=False, repr=False)

    @property
    def is_set(self) -> bool:
        return self._stopped

    def stop(self):
        self._stopped = True


def install_signal_handler(token: StopToken, sig: int = signal.SIGTERM):
    """Install SIGTERM handler that sets *token* and exits.

    Call this **once** at process start, NOT at module import time.
    """
    def _handler(signum, frame):
        token.stop()
        raise SystemExit(128 + signum)
    signal.signal(sig, _handler)


__all__ = ["StopToken", "install_signal_handler"]
