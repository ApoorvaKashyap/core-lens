"""Errors that name the nearest valid alternatives.

Generated and hand-written analysis code is repaired fastest when an error
says what *would* have worked.  :class:`UnknownColumnError` lists the closest
column names; :class:`~core_lens.places.PlaceNotFoundError` does the same for
place names.
"""

from __future__ import annotations

import difflib
from typing import Iterable

import polars as pl

# How many available column names to print before truncating the list.
_MAX_LISTED = 40


def suggest(name: str, available: Iterable[str], n: int = 3) -> list[str]:
    """Return up to ``n`` names from ``available`` closest to ``name``.

    A case-insensitive exact match comes first, then names that contain
    ``name`` or are contained in it (``precipitation`` -> ``dw_precipitation``),
    then spelling matches.

    Args:
        name (str): The name that was not found.
        available (Iterable[str]): Valid names.
        n (int, optional): Maximum number of suggestions.

    Returns:
        list[str]: Suggestions, best first (may be empty).

    """
    avail = list(dict.fromkeys(available))
    low = name.casefold()
    out: list[str] = [a for a in avail if a.casefold() == low]
    if len(low) >= 3:
        out += [
            a
            for a in avail
            if a not in out
            and (low in a.casefold() or a.casefold() in low)
            and len(a) >= 3
        ]
    out += [
        a
        for a in difflib.get_close_matches(name, avail, n=n + len(out), cutoff=0.6)
        if a not in out
    ]
    return out[:n]


class UnknownColumnError(ValueError, pl.exceptions.ColumnNotFoundError):
    """One or more column names do not exist.

    Subclasses both :class:`ValueError` and Polars'
    :class:`~polars.exceptions.ColumnNotFoundError`, so existing ``except``
    clauses for either keep working.

    Attributes:
        missing: The unknown column names.
        suggestions: ``{missing_name: [closest valid names]}``.
        available: All valid column names in that context.
        context: Where the lookup happened (e.g. ``"Result.derive"``).

    """

    def __init__(
        self,
        missing: list[str],
        available: Iterable[str],
        context: str,
        where: str = "this result",
    ) -> None:
        """Build the message from the missing and available names."""
        self.missing = list(missing)
        self.available = list(dict.fromkeys(available))
        self.context = context
        self.suggestions = {m: suggest(m, self.available) for m in self.missing}

        parts = []
        for m in self.missing:
            s = self.suggestions[m]
            parts.append(f"{m!r}: did you mean {s}?" if s else f"{m!r}: no close match")
        shown = sorted(self.available)
        listed = ", ".join(shown[:_MAX_LISTED])
        if len(shown) > _MAX_LISTED:
            listed += f", ... ({len(shown) - _MAX_LISTED} more)"
        noun = "column" if len(self.missing) == 1 else "columns"
        super().__init__(
            f"{context}: unknown {noun} in {where}: {'; '.join(parts)}. "
            f"Available columns: [{listed}]."
        )


def check_columns(
    names: Iterable[str],
    available: Iterable[str],
    context: str,
    where: str = "this result",
) -> None:
    """Raise :class:`UnknownColumnError` if any of ``names`` is not available.

    Args:
        names (Iterable[str]): Column names that will be used.
        available (Iterable[str]): Column names that exist.
        context (str): Caller name for the message.
        where (str, optional): What was searched, for the message.

    Raises:
        UnknownColumnError: If any name is missing.

    """
    avail = list(available)
    avail_set = set(avail)
    missing = [c for c in dict.fromkeys(names) if c not in avail_set]
    if missing:
        raise UnknownColumnError(missing, avail, context, where)


def expr_columns(*exprs: pl.Expr) -> list[str]:
    """Return the input column names an expression reads.

    Regex selectors (``pl.col("^ndvi_.*$")``) and wildcards (``pl.all()``)
    contribute no names, so they are never reported as unknown.

    Args:
        *exprs (pl.Expr): Polars expressions.

    Returns:
        list[str]: Distinct root column names, in order of appearance.

    """
    names: list[str] = []
    for e in exprs:
        meta = getattr(e, "meta", None)
        if meta is None:
            continue
        for n in meta.root_names():
            if n not in names:
                names.append(n)
    return names


class NotMaterialisedError(AttributeError):
    """A :class:`~core_lens.base.result.Result` member was used on a View.

    A :class:`~core_lens.base.view.View` only records *what* to load.  Data,
    statistics and plots live on the :class:`~core_lens.base.result.Result`
    returned by ``.static``, ``.annual`` or ``.sub_annual``.  The message
    names the resolutions the entity has and shows the corrected call.

    Subclasses :class:`AttributeError`, so ``hasattr(view, "stats")`` is
    ``False`` and ``getattr(view, "stats", default)`` returns ``default``.

    Attributes:
        name: The attribute that was looked up.
        resolutions: The resolutions the entity has, e.g.
            ``["static", "annual"]``.

    """

    def __init__(self, name: str, resolutions: list[str]) -> None:
        """Build the message from the attribute name and resolutions."""
        self.name = name
        self.resolutions = list(resolutions)
        example = "annual" if "annual" in self.resolutions else self.resolutions[0]
        super().__init__(
            f"View has no {name!r}: a View is not loaded yet. Pick a "
            f"resolution first ({', '.join('.' + r for r in self.resolutions)}), "
            f"which returns a Result, then use {name!r} on that, "
            f"e.g. view.{example}.{name}."
        )
