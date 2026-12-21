"""Clear errors for features that need an optional extra.

Statistics need ``core-lens[stats]`` and plotting needs ``core-lens[viz]``.
Their packages are imported inside the methods that use them, so
``import core_lens`` works (and stays fast) without them. Wrapping those
imports in :func:`requires` turns a bare ``ModuleNotFoundError`` into one that
names the extra to install::

    with requires("stats"):
        import scipy.stats as sp
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

__all__ = ["MissingExtraError", "requires"]


class MissingExtraError(ModuleNotFoundError):
    """Raised when a feature's optional dependencies are not installed."""


@contextmanager
def requires(extra: str) -> Iterator[None]:
    """Re-raise a missing import inside the block with the extra to install.

    Args:
        extra (str): The ``core-lens`` extra that provides the imports,
            e.g. ``"stats"`` or ``"viz"``.

    Yields:
        None: Run the imports inside the ``with`` block.

    Raises:
        MissingExtraError: If an import in the block fails because a module
            is not installed.

    """
    try:
        yield
    except ModuleNotFoundError as exc:
        if isinstance(exc, MissingExtraError):
            raise
        raise MissingExtraError(
            f"{exc.name or 'A required module'} is not installed; this feature needs "
            f"the {extra!r} extra: pip install 'core-lens[{extra}]'",
            name=exc.name,
        ) from exc
