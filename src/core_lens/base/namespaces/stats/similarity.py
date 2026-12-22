"""Similarity search and matched controls: ``result.stats.similarity``."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import polars as pl

from core_lens.base.namespaces.stats._common import _StatsBase, _coerce_method
from core_lens.base.namespaces.stats.enums import (
    SimilarityMethod,
)
from core_lens.errors import check_columns
from core_lens.places import basin_partition_filter
from core_lens.utils.polars_utils import (
    cached_read_schema,
    collect_lf,
    scan_with_key_filter,
)

if TYPE_CHECKING:
    from core_lens.base.result import Result


class SimilarityMixin(_StatsBase):
    """Nearest entities by feature distance."""

    def similarity(
        self,
        target: str | None = None,
        columns: dict[str, Any] | Sequence[str | pl.Expr] | None = None,
        method: SimilarityMethod = SimilarityMethod.EUCLIDEAN,
        top_n: int = 10,
        *,
        targets: Sequence[str] | None = None,
        match_on: Sequence[str] | None = None,
        candidates: pl.Expr | Sequence[str] | None = None,
        standardise: bool = True,
    ) -> Result:
        """Find the entities most similar to one or more targets across ``columns``.

        Each entity is a feature vector over ``columns`` (time-varying columns
        are averaged per entity).  Distances are computed on z-scored features
        unless ``standardise=False``.  For "find recovered micro-watersheds like
        these 60", combine exact context matching, a candidate pool and
        several targets::

            res.stats.similarity(
                targets=failing_ids,
                columns=["rainfall", "delta_g", "slope"],
                match_on=["aquifer_class", "canal_command"],
                candidates=pl.col("recovered"),
                top_n=3,
            )

        Args:
            target: Key value of a single reference entity.  Gives the
                single-target output layout.  Exactly one of ``target`` and
                ``targets`` is required.
            columns: The features.  Either a list of column names or named
                Polars expressions from ``result.data``, or a mapping
                ``{column_name: None | (resolution, filter_dict)}``:

                * ``None`` — use the column directly from ``result.data``.
                * ``(resolution, filter_dict)`` — fetch from the entity's file at
                  the given resolution (``"static"``, ``"annual"``,
                  ``"sub_annual"``).  Supported ``filter_dict`` keys:

                  - ``"year": int | (int, int)`` — year equality or range.
                  - ``"season": str`` — season label (``"kharif"`` etc.).
                  - ``"agg": str`` — time-aggregation before joining
                    (``"mean"`` default, ``"sum"``, ``"min"``, ``"max"``).

            method: Distance metric. A :class:`~core_lens.base.namespaces.stats.SimilarityMethod` enum value.
            top_n: Number of most-similar entities to return per target (default 10).
            targets: Key values of several reference entities.  Gives the
                multi-target output layout.  Targets with missing features
                are skipped with a warning.
            match_on: Columns of ``result.data`` that a match must equal
                exactly (e.g. aquifer class, canal command).  Each must be
                constant within an entity; entities with a null value never
                match.
            candidates: Restricts the pool of possible matches: a Polars
                expression (an entity qualifies if any of its rows satisfies
                it) or a list of key values.
            standardise: Z-score each feature over all entities before
                computing distances (default ``True``).

        Returns:
            Result: With ``target``: ``key_col | similarity_score | rank``.
            With ``targets``: ``target | match | similarity_score | distance | rank``.
            ``similarity_score`` is ``1 / (1 + distance)``.  A target never
            matches itself; fewer than ``top_n`` rows are returned when fewer
            entities qualify.

        Raises:
            ValueError: If ``method`` is invalid, both or neither of
                ``target`` / ``targets`` are given, no columns can be
                resolved, a ``match_on`` column varies within an entity, or
                the target(s) are not found.
            core_lens.errors.UnknownColumnError: For unknown column names.

        Under the hood:
            - Euclidean, Manhattan, and Cosine distances are computed using optimized NumPy operations.
            - Mahalanobis distance uses ``scipy.spatial.distance.mahalanobis``.

        """
        if columns is None:
            raise ValueError("StatsNamespace.similarity: columns is required.")
        if not isinstance(columns, dict):
            ns, names, exprs = self._with_exprs(list(columns))
            out = ns.similarity(
                target,
                {n: None for n in names},
                method,
                top_n,
                targets=targets,
                match_on=match_on,
                candidates=candidates,
                standardise=standardise,
            )
            return self._record_exprs(out, exprs) if exprs else out

        if (target is None) == (targets is None):
            raise ValueError(
                "StatsNamespace.similarity: pass exactly one of target= (one entity) "
                "or targets= (a list of entities)."
            )
        match_cols = list(match_on or [])
        cand_cols = (
            candidates.meta.root_names() if isinstance(candidates, pl.Expr) else []
        )
        self._check_columns(
            [c for c, spec in columns.items() if spec is None] + match_cols + cand_cols,
            "similarity",
        )
        method = _coerce_method(method, SimilarityMethod)
        if not isinstance(method, SimilarityMethod):
            raise ValueError(
                f"StatsNamespace.similarity: method must be a SimilarityMethod. "
                f"Valid options: {[e.name for e in SimilarityMethod]}."
            )

        key = self._r.key_cols[0]
        df = self._collect(
            key,
            *(c for c, spec in columns.items() if spec is None),
            *match_cols,
            *cand_cols,
        )

        # --- Build feature DataFrame ------------------------------------------
        # One row per entity: time-varying result columns are averaged so an
        # annual result does not yield one feature vector per entity-year.
        feat = df.select([key]).unique(maintain_order=True)
        direct = [c for c, spec in columns.items() if spec is None]
        if direct:
            feat = feat.join(
                df.group_by(key, maintain_order=True).agg(
                    [pl.col(c).mean() for c in direct]
                ),
                on=key,
                how="left",
                maintain_order="left",
            )

        for col_name, spec in columns.items():
            if spec is None:
                continue

            # spec = (resolution_str, filter_dict)
            if not (isinstance(spec, tuple) and len(spec) == 2):
                raise ValueError(
                    f"StatsNamespace.similarity: Column spec for {col_name!r} must be "
                    "None or a (resolution, filter_dict) tuple."
                )

            resolution_str, filter_dict = spec
            filter_dict = dict(filter_dict) if filter_dict else {}

            entity = self._r.entity
            path: str | None
            if resolution_str == "static":
                path = entity.static_path
            elif resolution_str == "annual":
                path = entity.annual_path
            elif resolution_str == "sub_annual":
                path = entity.sub_annual_path
            else:
                raise ValueError(
                    f"StatsNamespace.similarity: Unknown resolution {resolution_str!r} "
                    "in column spec. Valid: 'static', 'annual', 'sub_annual'."
                )

            if path is None:
                continue  # entity doesn't have this resolution

            try:
                abs_path = entity._resolve(path)
            except FileNotFoundError:
                continue

            schema = cached_read_schema(abs_path, entity._storage_options)

            check_columns(
                [col_name],
                schema,
                "StatsNamespace.similarity",
                where=f"the {resolution_str} data",
            )

            # Read only this result's entities, and for temporal data only
            # their basin partitions, instead of the whole dataset.
            feat_keys = feat.select(key)
            col_lf = scan_with_key_filter(
                abs_path,
                [key],
                feat_keys,
                time_expr=(
                    None
                    if resolution_str == "static"
                    else basin_partition_filter(
                        entity._resolve(entity.static_path),
                        abs_path,
                        [key],
                        feat_keys,
                        entity._storage_options or None,
                    )
                ),
                storage_options=entity._storage_options or None,
            )

            # Apply year filter.
            if "year" in filter_dict:
                yr = filter_dict["year"]
                profile = entity.schema_profile
                yr_col: str | None = None
                if resolution_str == "annual":
                    yr_col = profile.annual_time_col
                elif resolution_str == "sub_annual":
                    yr_col = profile.sub_annual_time_col
                # Fallback: look for a literal "year" integer column.
                if yr_col is None and "year" in schema:
                    yr_col = "year"
                if yr_col is not None:
                    if isinstance(yr, int):
                        col_lf = col_lf.filter(pl.col(yr_col) == yr)
                    else:
                        col_lf = col_lf.filter(pl.col(yr_col).is_between(yr[0], yr[1]))

            # Apply season filter.
            if "season" in filter_dict and "season" in schema:
                col_lf = col_lf.filter(pl.col("season") == filter_dict["season"])

            # Aggregate over time per entity.
            agg_fn = filter_dict.get("agg", "mean")
            if agg_fn == "sum":
                agg_expr = pl.col(col_name).sum().alias(col_name)
            elif agg_fn == "min":
                agg_expr = pl.col(col_name).min().alias(col_name)
            elif agg_fn == "max":
                agg_expr = pl.col(col_name).max().alias(col_name)
            else:  # mean (default)
                agg_expr = pl.col(col_name).mean().alias(col_name)

            if resolution_str == "static":
                # Static: no grouping needed — one row per entity.
                fetched = collect_lf(col_lf.select([key, col_name]))
            else:
                fetched = collect_lf(col_lf.group_by(key).agg(agg_expr))

            feat = feat.join(
                fetched.select([key, col_name]),
                on=key,
                how="left",
                maintain_order="left",
            )

        feature_cols = [c for c in feat.columns if c != key]

        if not feature_cols:
            raise ValueError(
                f"StatsNamespace.similarity: None of the specified columns "
                f"{list(columns)} could be resolved. "
                f"Available columns in result: {self._r.schema.names()}."
            )

        feat = feat.drop_nulls(subset=feature_cols)
        ids = feat[key].to_list()
        pos = {k: i for i, k in enumerate(ids)}

        wanted = [target] if target is not None else list(targets or [])
        found = [t for t in wanted if t in pos]
        skipped = [t for t in wanted if t not in pos]
        if target is not None and skipped:
            raise ValueError(
                f"StatsNamespace.similarity: Target entity {target!r} not found in "
                f"{key} column after resolving columns and dropping null rows."
            )
        if not found:
            raise ValueError(
                f"StatsNamespace.similarity: none of the targets {wanted} were found "
                "with complete features."
            )
        if skipped:
            warnings.warn(
                f"StatsNamespace.similarity: skipped {len(skipped)} target(s) without "
                f"complete features: {skipped[:10]}.",
                UserWarning,
                stacklevel=2,
            )

        allowed = np.ones(len(ids), dtype=bool)
        if candidates is not None:
            if isinstance(candidates, pl.Expr):
                cand_keys = set(df.filter(candidates)[key].to_list())
            else:
                cand_keys = set(candidates)
            allowed &= np.array([k in cand_keys for k in ids], dtype=bool)

        match_vals: list[np.ndarray] = []
        if match_cols:
            per_entity = df.group_by(key).agg(
                [pl.col(c).n_unique().alias(f"__n_{c}") for c in match_cols]
                + [pl.col(c).drop_nulls().first() for c in match_cols]
            )
            varying = [c for c in match_cols if (per_entity[f"__n_{c}"] > 1).any()]
            if varying:
                raise ValueError(
                    f"StatsNamespace.similarity: match_on column(s) {varying} vary "
                    "within an entity; use static columns (with_static) or filter "
                    "to one period first."
                )
            aligned = feat.select(key).join(
                per_entity.select([key, *match_cols]),
                on=key,
                how="left",
                maintain_order="left",
            )
            match_vals = [aligned[c].to_numpy() for c in match_cols]

        mat = feat.select(feature_cols).to_numpy().astype(float)
        if standardise:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                means = np.nanmean(mat, axis=0)
                stds = np.nanstd(mat, axis=0, ddof=1)
            stds[np.isnan(stds) | (stds == 0)] = 1.0
            norm = (mat - means) / stds
        else:
            norm = mat

        metric = method
        vi: np.ndarray | None = None
        if method is SimilarityMethod.MAHALANOBIS:
            try:
                vi = np.linalg.pinv(np.atleast_2d(np.cov(norm.T)))
            except np.linalg.LinAlgError as exc:
                warnings.warn(
                    "StatsNamespace.similarity: could not invert the covariance "
                    f"matrix ({exc}); using Euclidean distance instead.",
                    UserWarning,
                    stacklevel=2,
                )
                metric = SimilarityMethod.EUCLIDEAN

        def _distances(tvec: np.ndarray) -> np.ndarray:
            if metric is SimilarityMethod.EUCLIDEAN:
                return np.asarray(np.sqrt(np.sum((norm - tvec) ** 2, axis=1)))
            if metric is SimilarityMethod.MANHATTAN:
                return np.asarray(np.sum(np.abs(norm - tvec), axis=1))
            if metric is SimilarityMethod.COSINE:
                row_norms = np.linalg.norm(norm, axis=1)
                row_norms[row_norms == 0] = 1.0
                tnorm = np.linalg.norm(tvec) or 1.0
                return np.asarray(1.0 - (norm @ tvec) / (row_norms * tnorm))
            assert vi is not None
            diff = norm - tvec
            return np.asarray(
                np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", diff, vi, diff), 0.0))
            )

        rows: list[dict[str, Any]] = []
        for t in found:
            tidx = pos[t]
            dists = _distances(norm[tidx]).astype(float)
            ok = allowed.copy()
            ok[tidx] = False
            for vals in match_vals:
                tv = vals[tidx]
                if tv is None or (isinstance(tv, float) and np.isnan(tv)):
                    ok[:] = False
                else:
                    ok &= np.array([v == tv for v in vals], dtype=bool)
            dists[~ok] = np.inf
            order = [
                i for i in np.argsort(dists, kind="stable") if np.isfinite(dists[i])
            ]
            for rank, i in enumerate(order[:top_n], start=1):
                rows.append(
                    {
                        "target": t,
                        "match": ids[i],
                        "similarity_score": float(1.0 / (1.0 + dists[i])),
                        "distance": float(dists[i]),
                        "rank": rank,
                    }
                )

        key_dtype = df.schema[key]
        data = pl.DataFrame(
            rows,
            schema={
                "target": key_dtype,
                "match": key_dtype,
                "similarity_score": pl.Float64,
                "distance": pl.Float64,
                "rank": pl.Int64,
            },
        )
        if target is not None:
            data = data.select(pl.col("match").alias(key), "similarity_score", "rank")

        metadata: dict[str, Any] = {
            "method": method.value,
            "target": target,
            "targets": found if targets is not None else None,
            "targets_skipped": skipped,
            "columns": {k: v for k, v in columns.items()},
            "top_n": top_n,
            "match_on": match_cols,
            "candidates": (
                str(candidates)
                if isinstance(candidates, pl.Expr)
                else (len(list(candidates)) if candidates is not None else None)
            ),
            "standardise": standardise,
            "mahalanobis_fallback": metric is not method,
        }
        return self._r._replace(data=data, has_geometry=False, metadata=metadata)
