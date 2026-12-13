"""Compatibility entry point referenced by the challenge README.

The campaign pipeline lives in :mod:`agent`; this wrapper preserves the
starter command ``python code/main.py`` without duplicating pipeline logic.
"""

from __future__ import annotations

if __package__:
    from .agent import main
else:  # Executed directly as ``python code/main.py``.
    from agent import main


if __name__ == "__main__":
    raise SystemExit(main())
