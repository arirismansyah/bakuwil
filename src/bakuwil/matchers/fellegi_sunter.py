"""Fellegi-Sunter probabilistic record linkage with EM-estimated m/u probabilities.

Unlike a single string score, this weighs *several* fields (e.g. village + district + regency
names) by how informative agreement on each field is, learned from the data itself:

* **m** = P(field agrees at level *l* | records truly match)
* **u** = P(field agrees at level *l* | records don't match)

Agreement levels come from a string similarity (default Jaro-Winkler) cut at ``levels``. The
EM algorithm (Fellegi & Sunter 1969; Winkler 1988) estimates m, u and the match prevalence
from the candidate pairs, and each pair gets a posterior match probability. The reported
``match_score`` is that probability x 100.
"""

from __future__ import annotations

import warnings
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from rapidfuzz import process

from ..reference import NORM, ROW, Reference
from .base import BaseMatcher, UniqueOutput, topk_from_matrix
from .fuzzy import SCORERS


def _pairwise(scorer, scale, a: list[str], b: list[str]) -> np.ndarray:
    if hasattr(process, "cpdist"):
        return np.asarray(process.cpdist(a, b, scorer=scorer, workers=-1, dtype=np.float32)) * (scale / 100.0)
    return np.array([scorer(x, y) for x, y in zip(a, b)], dtype=np.float32) * (scale / 100.0)


class FellegiSunterMatcher(BaseMatcher):
    """Multi-field probabilistic matcher.

    Parameters
    ----------
    fields : ``{source_col: reference_col}`` for the *additional* comparison fields. The main
        ``column`` passed to :meth:`match` is always compared with the reference name (and
        aliases). Example: ``{"kab_name": "nama_kab", "prov_name": "nama_prov"}``.
    comparator : scorer used to compute similarity (see :func:`available_scorers`).
    levels : descending similarity cut-offs in 0..1 defining agreement levels. Default
        ``(1.0, 0.92, 0.80)`` -> exact / very close / close / disagree.
    candidates : candidate regions per query, pre-selected on the main name (default 20).
    candidate_scorer : scorer for that pre-selection (default ``token_set_ratio``).
    threshold : minimum posterior probability x 100 to accept (default 90).
    m, u : optional fixed probabilities ``{field: [p_level0..p_levelK]}``; when given (or
        ``fit=False``) EM is skipped for those values.
    prior : optional fixed prevalence P(match) of a candidate pair.
    min_pairs : below this many candidate pairs EM is not run (defaults / last fit used).
    """

    method = "fellegi_sunter"
    default_threshold = 90.0

    def __init__(
        self,
        fields: Mapping[str, str] | None = None,
        *args: Any,
        comparator: str = "jaro_winkler",
        levels: Sequence[float] = (1.0, 0.92, 0.80),
        candidates: int = 20,
        candidate_scorer: str = "token_set_ratio",
        m: Mapping[str, Sequence[float]] | None = None,
        u: Mapping[str, Sequence[float]] | None = None,
        prior: float | None = None,
        fit: bool = True,
        max_iter: int = 200,
        tol: float = 1e-6,
        min_pairs: int = 200,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.fields = dict(fields or {})
        self.comparator = comparator
        self._cmp, self._cmp_scale = SCORERS[comparator]
        self._cand, self._cand_scale = SCORERS[candidate_scorer]
        self.candidate_scorer = candidate_scorer
        self.levels = sorted((float(x) for x in levels), reverse=True)
        self.candidates = int(candidates)
        self.fixed_m = {k: np.asarray(v, float) for k, v in (m or {}).items()}
        self.fixed_u = {k: np.asarray(v, float) for k, v in (u or {}).items()}
        self.prior = prior
        self.fit = fit
        self.max_iter = max_iter
        self.tol = tol
        self.min_pairs = min_pairs
        self.fitted_: dict[str, Any] | None = None

    def _extra_query_cols(self) -> list[str]:
        return list(self.fields)

    # ------------------------------------------------------------------ comparison
    def _level(self, sim: np.ndarray) -> np.ndarray:
        lv = np.zeros(sim.shape, dtype=np.int8)
        k = len(self.levels)
        for i, cut in enumerate(self.levels):  # highest cut -> highest level
            lv = np.where((lv == 0) & (sim >= cut - 1e-9), k - i, lv)
        return lv

    def _gammas(self, queries: pd.DataFrame, pairs_q: np.ndarray, pairs_pos: np.ndarray,
                ref_table: pd.DataFrame, reference: Reference) -> tuple[np.ndarray, list[str]]:
        norm = reference.normalizer
        names = ["name"]
        qn = queries["q"].values[pairs_q].tolist()
        rn = ref_table.loc[pairs_pos, NORM].values.tolist()
        cols = [self._level(_pairwise(self._cmp, self._cmp_scale, qn, rn))]
        rows = ref_table.loc[pairs_pos, ROW].values
        for src, rc in self.fields.items():
            qv = norm.normalize_series(pd.Series(queries[src].values[pairs_q])).values
            rv_all = norm.normalize_series(reference.data[rc]).values
            rv = rv_all[rows]
            sim = _pairwise(self._cmp, self._cmp_scale, qv.tolist(), rv.tolist())
            lv = self._level(sim).astype(np.int8)
            missing = (qv == "") | (rv == "")
            lv[missing] = -1
            cols.append(lv)
            names.append(src)
        return np.vstack(cols).T, names

    # ------------------------------------------------------------------ EM
    def _init_params(self, names: list[str]) -> tuple[float, dict, dict]:
        k = len(self.levels) + 1
        m0 = np.linspace(0.05, 1.0, k) ** 2
        u0 = np.linspace(1.0, 0.05, k) ** 2
        m = {f: self.fixed_m.get(f, m0 / m0.sum()) for f in names}
        u = {f: self.fixed_u.get(f, u0 / u0.sum()) for f in names}
        p = self.prior if self.prior is not None else 1.0 / max(2, self.candidates)
        if self.fitted_ is not None:
            m = {f: self.fixed_m.get(f, np.asarray(self.fitted_["m"].get(f, m[f]))) for f in names}
            u = {f: self.fixed_u.get(f, np.asarray(self.fitted_["u"].get(f, u[f]))) for f in names}
            p = self.prior if self.prior is not None else self.fitted_["prior"]
        return p, m, u

    def _loglik(self, G: np.ndarray, names: list[str], m: dict, u: dict) -> tuple[np.ndarray, np.ndarray]:
        lm = np.zeros(len(G))
        lu = np.zeros(len(G))
        for j, f in enumerate(names):
            g = G[:, j]
            ok = g >= 0
            lm[ok] += np.log(np.clip(m[f][g[ok]], 1e-12, None))
            lu[ok] += np.log(np.clip(u[f][g[ok]], 1e-12, None))
        return lm, lu

    def _em(self, G: np.ndarray, names: list[str]):
        p, m, u = self._init_params(names)
        k = len(self.levels) + 1
        iters = 0
        if self.fit and len(G) >= self.min_pairs:
            prev = -np.inf
            for iters in range(1, self.max_iter + 1):
                lm, lu = self._loglik(G, names, m, u)
                a = np.log(p) + lm
                b = np.log1p(-p) + lu
                mx = np.maximum(a, b)
                ll = float(np.sum(mx + np.log(np.exp(a - mx) + np.exp(b - mx))))
                w = 1.0 / (1.0 + np.exp(b - a))  # P(match | gamma)
                if self.prior is None:
                    p = float(np.clip(w.mean(), 1e-6, 1 - 1e-6))
                for j, f in enumerate(names):
                    g = G[:, j]
                    ok = g >= 0
                    if f not in self.fixed_m:
                        cnt = np.bincount(g[ok], weights=w[ok], minlength=k) + 1e-3
                        m[f] = cnt / cnt.sum()
                    if f not in self.fixed_u:
                        cnt = np.bincount(g[ok], weights=1 - w[ok], minlength=k) + 1e-3
                        u[f] = cnt / cnt.sum()
                if abs(ll - prev) < self.tol * max(1.0, abs(ll)):
                    break
                prev = ll
        elif self.fit and self.fitted_ is None:
            warnings.warn(f"FellegiSunterMatcher: only {len(G)} candidate pairs (< min_pairs={self.min_pairs}); "
                          "using default m/u probabilities instead of EM.", stacklevel=3)
        return p, m, u, iters

    # ------------------------------------------------------------------ main
    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        names_arr = ref_table[NORM].values.astype(str)
        uniq_names, inverse = np.unique(names_arr, return_inverse=True)
        positions = ref_table.index.values
        by_name: dict[int, list[int]] = {}
        for pos, ui in zip(positions, inverse):
            by_name.setdefault(int(ui), []).append(int(pos))

        sc = process.cdist(queries["q"].tolist(), uniq_names.tolist(), scorer=self._cand, workers=-1, dtype=np.float32)
        idx, _ = topk_from_matrix(np.asarray(sc), self.candidates)
        pq, pp = [], []
        for qi in range(len(queries)):
            for ui in idx[qi]:
                for pos in by_name[int(ui)]:
                    pq.append(qi)
                    pp.append(pos)
        if not pq:
            return UniqueOutput(candidates=[[] for _ in range(len(queries))])
        pq_a, pp_a = np.asarray(pq), np.asarray(pp)
        G, fnames = self._gammas(queries, pq_a, pp_a, ref_table, reference)
        p, m, u, iters = self._em(G, fnames)
        self.fitted_ = {"prior": p, "m": {f: m[f].round(6).tolist() for f in fnames},
                        "u": {f: u[f].round(6).tolist() for f in fnames}, "iterations": iters,
                        "pairs": int(len(G)), "levels": self.levels}
        lm, lu = self._loglik(G, fnames, m, u)
        a = np.log(p) + lm
        b = np.log1p(-p) + lu
        post = 1.0 / (1.0 + np.exp(np.clip(b - a, -50, 50)))
        cands: list[list[tuple[int, float]]] = [[] for _ in range(len(queries))]
        for qi, pos, pr in zip(pq_a, pp_a, post):
            cands[qi].append((int(pos), float(pr * 100.0)))
        return UniqueOutput(candidates=cands)

    def match_weights(self) -> pd.DataFrame:
        """Fitted m, u and log2(m/u) agreement weights per field and level."""
        if not self.fitted_:
            raise RuntimeError("Run match() first.")
        rows = []
        k = len(self.levels) + 1
        labels = ["disagree"] + [f">={c:g}" for c in reversed(self.levels)]
        for f in self.fitted_["m"]:
            for lvl in range(k):
                mm, uu = self.fitted_["m"][f][lvl], self.fitted_["u"][f][lvl]
                rows.append({"field": f, "level": lvl, "label": labels[lvl], "m": mm, "u": uu,
                             "weight_log2": float(np.log2(max(mm, 1e-12) / max(uu, 1e-12)))})
        return pd.DataFrame(rows)

    def match(self, data, column=None, reference=None, **kwargs):
        res = super().match(data, column, reference, **kwargs)
        if self.fitted_:
            res.extra["fellegi_sunter"] = self.fitted_
        return res

    def params(self) -> dict[str, Any]:
        return {"fields": self.fields, "comparator": self.comparator, "levels": self.levels,
                "candidates": self.candidates, **super().params()}
