"""Matcher base class: the shared machinery behind every matching method.

Subclasses only implement :meth:`BaseMatcher._match_unique`, which receives *distinct*
normalised queries (already split by block) plus the slice of the reference they may match,
and returns ranked candidates. The base class handles normalisation, de-duplication,
blocking, thresholds, tie/ambiguity handling, attaching reference attributes and timing.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .._utils import logger
from ..normalize import Normalizer
from ..reference import CODE, MARKERS, NORM, ROW, Reference
from ..result import Cols, Status, StepResult

Candidates = list[tuple[int, float]]  # (position in reference.table, score 0-100)


@dataclass
class UniqueOutput:
    """What :meth:`BaseMatcher._match_unique` returns, aligned with its query frame."""

    candidates: list[Candidates]
    extra: pd.DataFrame | None = None  # per-query extra columns (e.g. lat/lon)
    status: list[str | None] | None = None  # optional explicit status override
    notes: list[str | None] | None = None


class BaseMatcher:
    """Base class for all matchers.

    Parameters
    ----------
    threshold : minimum score (0-100) to accept a match. ``None`` -> matcher default.
    normalizer : overrides the reference's normaliser for the query side (and the reference
        side is re-normalised with it too). Preset name, dict or :class:`Normalizer`.
    block_on : ``{source_col: reference_col}`` -- only compare records whose values in these
        columns are equal (e.g. the already-known district code or name). Hugely reduces
        false positives for repeated names (many villages share a name).
    block_normalize : normalise block values before comparing (set False for codes).
    block_missing : ``"all"`` (search the full reference when the block value is empty) or
        ``"skip"`` (leave such rows unmatched).
    tie_break : what to do when several *different* regions share the best score:
        ``"flag"`` (status ``ambiguous``), ``"shortest_code"``, ``"first"``.
    ambiguity_margin : treat candidates within this many points of the best as tied.
    top_k : keep this many ranked candidates in ``match_candidates`` (0 = don't store).
    ref_cols : reference columns to attach (default: ``reference.keep_cols``).
    ref_prefix : prefix for attached reference columns (collisions get suffix ``_ref``).
    name : step name used in reports/outputs (default: the method name).
    """

    method = "base"
    default_threshold: float = 0.0

    def __init__(
        self,
        threshold: float | None = None,
        normalizer: Normalizer | str | dict | None = None,
        block_on: Mapping[str, str] | None = None,
        block_normalize: bool = True,
        block_missing: str = "all",
        tie_break: str = "flag",
        ambiguity_margin: float = 0.0,
        top_k: int = 0,
        ref_cols: Sequence[str] | None = None,
        ref_prefix: str = "",
        name: str | None = None,
        show_progress: bool = True,
    ):
        if tie_break not in ("flag", "shortest_code", "first"):
            raise ValueError("tie_break must be 'flag', 'shortest_code' or 'first'")
        if block_missing not in ("all", "skip"):
            raise ValueError("block_missing must be 'all' or 'skip'")
        self.threshold = self.default_threshold if threshold is None else float(threshold)
        self.normalizer = Normalizer.from_config(normalizer) if normalizer is not None else None
        self.block_on = dict(block_on or {})
        self.block_normalize = block_normalize
        self.block_missing = block_missing
        self.tie_break = tie_break
        self.ambiguity_margin = float(ambiguity_margin)
        self.top_k = int(top_k)
        self.ref_cols = list(ref_cols) if ref_cols is not None else None
        self.ref_prefix = ref_prefix
        self.name = name or self.method
        self.show_progress = show_progress

    # ------------------------------------------------------------------ to override
    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        """Rank candidates for each distinct query.

        ``queries`` has column ``q`` (normalised query) plus the raw source columns listed by
        :meth:`_extra_query_cols`. ``ref_table`` is a slice of ``reference.table`` (index =
        positions in ``reference.table``). Return one ranked candidate list per query.
        """
        raise NotImplementedError

    def _extra_query_cols(self) -> list[str]:
        """Raw source columns (besides the main column) a matcher needs per query."""
        return []

    def params(self) -> dict[str, Any]:
        p = {"threshold": self.threshold, "tie_break": self.tie_break}
        if self.block_on:
            p["block_on"] = self.block_on
        if self.ambiguity_margin:
            p["ambiguity_margin"] = self.ambiguity_margin
        return p

    def _needs_column(self) -> bool:
        return True

    # ------------------------------------------------------------------ main entry point
    def match(
        self,
        data: pd.DataFrame,
        column: str | None = None,
        reference: Reference | None = None,
        *,
        weight_col: str | None = None,
        step: str | None = None,
    ) -> StepResult:
        """Match ``data[column]`` against ``reference``; returns a :class:`StepResult`."""
        t0 = time.perf_counter()
        step = step or self.name
        if reference is None:
            raise ValueError(f"{type(self).__name__}.match() needs a reference")
        if self._needs_column() and (column is None or column not in data.columns):
            raise KeyError(f"Column {column!r} not found in data")
        for src in self.block_on:
            if src not in data.columns:
                raise KeyError(f"block_on source column {src!r} not found in data")
        for ref_c in self.block_on.values():
            if ref_c not in reference.data.columns:
                raise KeyError(f"block_on reference column {ref_c!r} not found in reference")

        ref = reference
        if self.normalizer is not None and self.normalizer != reference.normalizer:
            ref = Reference(reference.data, reference.name_col, reference.code_col, reference.alias_cols,
                            reference.keep_cols, self.normalizer, reference.alias_sep, label=reference.label)
        norm = ref.normalizer

        n = len(data)
        if self._needs_column():
            q = norm.normalize_series(data[column].reset_index(drop=True), keep_if_empty=False)
        else:
            q = self._build_queries(data, norm).fillna("").astype(str)

        # query keys: normalised text + block values + extra raw columns
        key = pd.DataFrame({"q": q.values})
        if self._needs_column() and norm.markers:
            key["_qm"] = norm.markers_series(data[column].reset_index(drop=True)).values
        bcols = []
        for i, src in enumerate(self.block_on):
            bc = f"_b{i}"
            vals = data[src].reset_index(drop=True)
            key[bc] = norm.normalize_series(vals).values if self.block_normalize else vals.astype(object).where(vals.notna(), "").astype(str).str.strip().values
            bcols.append(bc)
        extra_cols = [c for c in self._extra_query_cols() if c in data.columns]
        for c in extra_cols:
            key[c] = data[c].reset_index(drop=True).values

        empty = key["q"].eq("")
        uniq = key.loc[~empty].drop_duplicates().reset_index(drop=True)
        logger.info("[%s] %d rows, %d distinct queries", step, n, len(uniq))

        # reference block keys
        if bcols:
            ref_keys = pd.DataFrame({bc: (ref.block_values(rc, self.block_normalize).values) for bc, rc in zip(bcols, self.block_on.values())},
                                    index=ref.table.index)
            ref_groups = ref_keys.groupby(bcols, sort=False).indices if len(bcols) > 1 else ref_keys.groupby(bcols[0], sort=False).indices
        else:
            ref_groups = None

        results: list[Candidates | None] = [None] * len(uniq)
        statuses: list[str | None] = [None] * len(uniq)
        notes: list[str | None] = [None] * len(uniq)
        extras: list[pd.DataFrame] = []

        if ref_groups is None:
            groups = [(None, np.arange(len(uniq)))]
        else:
            groups = list(uniq.groupby(bcols if len(bcols) > 1 else bcols[0], sort=False).indices.items())

        for gkey, qidx in groups:
            if ref_groups is None:
                ref_sub = ref.table
            else:
                gtuple = gkey if isinstance(gkey, tuple) else (gkey,)
                if any(v in ("", None) or pd.isna(v) for v in gtuple):
                    if self.block_missing == "skip":
                        for i in qidx:
                            results[i], statuses[i] = [], Status.NO_CANDIDATE
                        continue
                    ref_sub = ref.table
                else:
                    pos = ref_groups.get(gkey)
                    if pos is None or len(pos) == 0:
                        for i in qidx:
                            results[i], statuses[i] = [], Status.NO_CANDIDATE
                        continue
                    ref_sub = ref.table.iloc[pos]
            qframe = uniq.iloc[qidx].reset_index(drop=True)
            out = self._match_unique(qframe, ref_sub, ref)
            for j, i in enumerate(qidx):
                results[i] = out.candidates[j]
                if out.status is not None and out.status[j] is not None:
                    statuses[i] = out.status[j]
                if out.notes is not None:
                    notes[i] = out.notes[j]
            if out.extra is not None:
                ex = out.extra.reset_index(drop=True).copy()
                ex["_uid"] = qidx
                extras.append(ex)

        qms = uniq["_qm"].tolist() if "_qm" in uniq else [""] * len(uniq)
        decided = [self._decide(c, ref, s, qm) for c, s, qm in zip(results, statuses, qms)]
        uniq[Cols.CODE] = [d[0] for d in decided]
        uniq["_ref_row"] = [d[1] for d in decided]
        uniq[Cols.SCORE] = [d[2] for d in decided]
        uniq[Cols.STATUS] = [d[3] for d in decided]
        uniq[Cols.NOTE] = [d[4] or nt for d, nt in zip(decided, notes)]
        if self.top_k:
            uniq[Cols.CANDIDATES] = [self._fmt_candidates(c, ref) for c in results]
        if extras:
            ex = pd.concat(extras, ignore_index=True).set_index("_uid").sort_index()
            for c in ex.columns:
                uniq[c] = ex[c].reindex(range(len(uniq))).values

        merged = key.reset_index().merge(uniq, on=list(key.columns), how="left").set_index("index").sort_index()
        for c in (Cols.CODE, Cols.STATUS, Cols.NOTE):
            merged[c] = merged[c].astype(object)
        merged.loc[empty.values, Cols.STATUS] = Status.EMPTY

        res_cols = [c for c in merged.columns if c not in key.columns and c != "_ref_row"]
        out_df = data.copy()
        out_df[Cols.QUERY] = key["q"].values
        for c in res_cols:
            out_df[c] = merged[c].values
        ref_rows = merged["_ref_row"].fillna(-1).astype(int).values
        out_df[Cols.NAME] = ref.name_of(ref_rows)
        out_df[Cols.METHOD] = self.method
        out_df[Cols.STEP] = step
        out_df[Cols.STATUS] = out_df[Cols.STATUS].fillna(Status.NO_CANDIDATE)
        # unmatched rows keep score/candidates for diagnosis but no code
        unm = out_df[Cols.STATUS] != Status.MATCHED
        out_df.loc[unm, [Cols.CODE, Cols.NAME]] = None
        ref_rows = np.where(unm.values, -1, ref_rows)

        attached = self._attach_ref(out_df, ref, ref_rows)
        elapsed = time.perf_counter() - t0
        logger.info("[%s] matched %d/%d in %.2fs", step, int((~unm).sum()), n, elapsed)
        return StepResult(
            data=attached[0], step=step, method=self.method, column=column, params=self.params(),
            elapsed=elapsed, weight_col=weight_col, ref_cols=attached[1],
            input_cols=list(data.columns),
            extra={"n_unique_queries": int(len(uniq))},
        )

    # ------------------------------------------------------------------ helpers
    def _build_queries(self, data: pd.DataFrame, norm: Normalizer) -> pd.Series:
        raise NotImplementedError

    def _decide(self, cands: Candidates | None, ref: Reference, forced: str | None, query_markers: str = ""):
        """-> (code, ref_row, score, status, note)"""
        if not cands:
            return None, -1, np.nan, forced or Status.NO_CANDIDATE, None
        cands = sorted(((p, round(float(s), 4)) for p, s in cands), key=lambda c: -c[1])
        best_pos, best = cands[0]
        rows = ref.table[ROW].values
        codes = ref.table[CODE].values
        if forced is not None and forced != Status.MATCHED:
            return None, -1, best, forced, None
        if best < self.threshold:
            return None, -1, best, Status.BELOW_THRESHOLD, None
        tied = [p for p, s in cands if s >= best - self.ambiguity_margin - 1e-9]
        tied_rows = list(dict.fromkeys(rows[p] for p in tied))
        note = None
        if len(tied_rows) > 1 and query_markers:
            # e.g. "Kab. Bogor" ties KAB. BOGOR / KOTA BOGOR: keep candidates sharing the marker
            qset = set(query_markers.split(","))
            marks = ref.table[MARKERS].values
            keep = [p for p in tied if qset & set(str(marks[p]).split(","))]
            keep_rows = list(dict.fromkeys(rows[p] for p in keep))
            if len(keep_rows) == 1:
                p = keep[0]
                return (codes[p], int(rows[p]), float(best), Status.MATCHED,
                        f"tie between {len(tied_rows)} resolved by marker {query_markers}")
        if len(tied_rows) > 1:
            tied_codes = [codes[p] for p in tied]
            note = f"{len(tied_rows)} tied candidates: " + ", ".join(dict.fromkeys(map(str, tied_codes)))
            if self.tie_break == "flag":
                return None, -1, best, Status.AMBIGUOUS, note[:500]
            if self.tie_break == "shortest_code":
                best_pos = min(tied, key=lambda p: (len(str(codes[p])), str(codes[p])))
            # 'first' keeps best_pos
        return codes[best_pos], int(rows[best_pos]), float(best), Status.MATCHED, (note[:500] if note else None)

    def _fmt_candidates(self, cands: Candidates | None, ref: Reference) -> list[dict] | None:
        if not cands:
            return None
        cands = sorted(cands, key=lambda c: -c[1])[: self.top_k]
        t = ref.table
        return [{"code": t.at[p, CODE], "name": t.at[p, "_rm_name"], "score": round(float(s), 3)} for p, s in cands]

    def _attach_ref(self, df: pd.DataFrame, ref: Reference, ref_rows: np.ndarray) -> tuple[pd.DataFrame, list[str]]:
        cols = self.ref_cols if self.ref_cols is not None else ref.keep_cols
        cols = [c for c in cols if c in ref.data.columns]
        if not cols:
            return df, []
        attrs = ref.attributes(ref_rows, cols)
        names = []
        for c in cols:
            new = f"{self.ref_prefix}{c}"
            if new in df.columns:  # never clobber a source column
                new = f"{new}_ref"
            df[new] = attrs[c].values
            names.append(new)
        return df, names

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{k}={v!r}' for k, v in self.params().items())})"


def topk_from_matrix(scores: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise top-k (indices, scores) sorted descending."""
    k = max(1, min(k, scores.shape[1]))
    if k == scores.shape[1]:
        idx = np.argsort(-scores, axis=1)
    else:
        idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1)
        idx = np.take_along_axis(idx, order, axis=1)
    return idx, np.take_along_axis(scores, idx, axis=1)


class ScoringMatcher(BaseMatcher):
    """Base for matchers that score every query against every candidate name (0-100).

    Subclasses implement :meth:`score_matrix`. Distinct reference names are scored once and
    expanded back, so regions sharing a name show up as ties (-> ambiguity handling).
    """

    default_threshold = 90.0
    chunk_cells: int = 20_000_000

    def __init__(self, *args: Any, candidates: int = 5, min_candidate_score: float = 0.0, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.candidates = max(2, int(candidates), self.top_k)
        self.min_candidate_score = float(min_candidate_score)

    def score_matrix(self, queries: list[str], choices: list[str]) -> np.ndarray:
        raise NotImplementedError

    def prepare(self, choices: list[str]) -> None:
        """Hook called once per reference slice before scoring (e.g. fit a vectoriser)."""

    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        names = ref_table[NORM].values
        uniq_names, inverse = np.unique(names.astype(str), return_inverse=True)
        positions = ref_table.index.values
        by_name: dict[int, list[int]] = {}
        for pos, u in zip(positions, inverse):
            by_name.setdefault(int(u), []).append(int(pos))
        choices = uniq_names.tolist()
        self.prepare(choices)
        qs = queries["q"].tolist()
        out: list[Candidates] = []
        step = max(1, self.chunk_cells // max(1, len(choices)))
        it = range(0, len(qs), step)
        if self.show_progress and len(qs) > step:
            from tqdm.auto import tqdm

            it = tqdm(it, desc=f"{self.name}", unit="chunk")
        for start in it:
            m = np.asarray(self.score_matrix(qs[start : start + step], choices), dtype=float)
            idx, sc = topk_from_matrix(m, self.candidates)
            for r in range(m.shape[0]):
                c: Candidates = []
                for u, s in zip(idx[r], sc[r]):
                    if s < self.min_candidate_score:
                        continue
                    c.extend((p, float(s)) for p in by_name[int(u)])
                out.append(c)
        return UniqueOutput(candidates=out)

    def params(self) -> dict[str, Any]:
        return {**super().params(), "candidates": self.candidates}
