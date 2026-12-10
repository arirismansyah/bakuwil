"""LLM-assisted matching: a model picks the right region from a shortlist.

The model never invents codes: a candidate matcher (fuzzy by default) proposes a shortlist
from *your* reference, and the model either picks one of those candidates or says none fits.
Decisions are cached, so re-runs and resumed runs don't pay twice.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd

from .._utils import logger
from ..geocode.cache import GeocodeCache
from ..matchers.base import BaseMatcher, ScoringMatcher, UniqueOutput
from ..matchers.fuzzy import FuzzyMatcher
from ..reference import CODE, NAME, ROW, Reference
from ..result import Status
from .clients import LLMBackend, make_llm

SYSTEM_PROMPT = """You match messy, free-text place names to an official list of administrative regions.

For each item you get the text as written in the source data, optional context fields from the same record, and a numbered shortlist of candidate regions from the official reference (with their parent regions where available).

Choose the candidate that refers to the same place. Account for typos, abbreviations, old or regional spellings, missing or extra administrative prefixes (e.g. "Kab.", "Kota", "District of"), word order, and names of facilities (hospitals, clinics, schools) that reveal where they are located.

If no candidate clearly refers to the same place, or two candidates remain equally plausible after using the context, return choice null rather than guessing. A wrong match is worse than no match.

confidence is your probability (0 to 1) that the chosen candidate is correct; for null choices give your confidence that none of the candidates fits. Keep reason to one short sentence."""


class LLMMatcher(BaseMatcher):
    """Ask an LLM to choose among shortlisted reference candidates.

    Parameters
    ----------
    llm : which model to ask. Any of:

        * ``"provider:model"`` -- ``"openai:<model>"``, ``"gemini:<model>"``, ``"ollama:<model>"``,
          ``"azure:<deployment>"`` (+ ``base_url``), ``"openrouter:<model>"``, ``"groq:<model>"``,
          ``"claude:claude-opus-5-5"``, ``"litellm:<litellm-model>"`` ... (see
          :func:`~bakuwil.llm.available_providers`); extra settings go in ``llm_kwargs``
        * a backend instance: :class:`ClaudeLLM`, :class:`OpenAICompatibleLLM`, :class:`LiteLLM`
        * a function ``fn(system, user, json_schema) -> dict | str``
        * ``None`` -> :class:`ClaudeLLM` with its defaults
    candidate_matcher : scoring matcher that builds the shortlist (default ``FuzzyMatcher("wratio")``).
    n_candidates : shortlist size per query (default 8).
    min_candidate_score : drop shortlist entries scoring below this (default 40).
    context_cols : source columns shown to the model as context (e.g. full address, facility).
    ref_context_cols : reference columns shown next to each candidate (e.g. parent names).
    instructions : extra domain notes appended to the system prompt.
    batch_size : items per request (default 20).
    max_workers : concurrent requests (default 4).
    threshold : minimum confidence x 100 to accept (default 70).
    cache : path to a SQLite cache of decisions (recommended).
    llm_kwargs : passed to the backend when ``llm`` is a name (``base_url``, ``api_key_env``,
        ``temperature``, ``effort`` ...).
    """

    method = "llm"
    default_threshold = 70.0

    def __init__(
        self,
        llm: LLMBackend | str | Callable | None = None,
        *args: Any,
        candidate_matcher: ScoringMatcher | None = None,
        n_candidates: int = 8,
        min_candidate_score: float = 40.0,
        context_cols: Sequence[str] | None = None,
        ref_context_cols: Sequence[str] | None = None,
        instructions: str | None = None,
        batch_size: int = 20,
        max_workers: int = 4,
        cache: GeocodeCache | str | os.PathLike | None = None,
        llm_kwargs: dict | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.llm = make_llm(llm, **(llm_kwargs or {}))
        self.candidate_matcher = candidate_matcher or FuzzyMatcher("wratio", show_progress=False)
        self.candidate_matcher.candidates = max(int(n_candidates), 2)
        self.candidate_matcher.min_candidate_score = float(min_candidate_score)
        self.n_candidates = int(n_candidates)
        self.min_candidate_score = float(min_candidate_score)
        self.context_cols = list(context_cols or [])
        self.ref_context_cols = list(ref_context_cols or [])
        self.instructions = instructions
        self.batch_size = max(1, int(batch_size))
        self.max_workers = max(1, int(max_workers))
        self.cache = GeocodeCache.coerce(cache)
        self.system_prompt = SYSTEM_PROMPT + (f"\n\nDomain notes:\n{instructions.strip()}" if instructions else "")
        self._cache_ns = "llm|" + hashlib.sha1(json.dumps([self.system_prompt, self.llm.params()], sort_keys=True).encode()).hexdigest()[:16]

    def _extra_query_cols(self) -> list[str]:
        return list(self.context_cols)

    def _needs_column(self) -> bool:
        return True

    def match(self, data, column=None, reference=None, **kwargs):
        self._current_column = column
        self._raw_by_norm: dict[str, str] = {}
        if column is not None and column in data.columns and reference is not None:
            norm = (self.normalizer or reference.normalizer)
            for v in pd.unique(data[column].dropna().astype(str)):
                self._raw_by_norm.setdefault(norm.normalize(v), v)
        res = super().match(data, column, reference, **kwargs)
        res.extra["llm_usage"] = self.llm.usage()
        return res

    # ------------------------------------------------------------------ prompt building
    def _item(self, i: int, q: str, row: pd.Series, cands: list[tuple[int, float]], ref_table: pd.DataFrame,
              reference: Reference) -> dict[str, Any]:
        ctx = {c: (None if pd.isna(row.get(c)) else str(row.get(c))) for c in self.context_cols}
        cl = []
        for k, (pos, sc) in enumerate(cands):
            entry = {"n": k + 1, "name": str(ref_table.at[pos, NAME]), "code": str(ref_table.at[pos, CODE])}
            r = int(ref_table.at[pos, ROW])
            for c in self.ref_context_cols:
                v = reference.data.at[r, c]
                if v is not None and not pd.isna(v):
                    entry[c] = str(v)
            cl.append(entry)
        item = {"item": i, "text": self._raw_by_norm.get(q, q)}
        if any(v for v in ctx.values()):
            item["context"] = {k: v for k, v in ctx.items() if v}
        item["candidates"] = cl
        return item

    def _key(self, item: dict[str, Any]) -> str:
        body = {k: v for k, v in item.items() if k != "item"}
        return hashlib.sha1(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def _ask(self, items: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
        user = ("Match each item to one of its candidates. Answer for every item.\n\n"
                + json.dumps(items, ensure_ascii=False, indent=1))
        decisions = self.llm.decide(self.system_prompt, user)
        return {int(d["item"]): d for d in decisions}

    # ------------------------------------------------------------------ main
    def _match_unique(self, queries: pd.DataFrame, ref_table: pd.DataFrame, reference: Reference) -> UniqueOutput:
        short = self.candidate_matcher._match_unique(queries, ref_table, reference).candidates
        n = len(queries)
        cands_out: list[list[tuple[int, float]]] = [[] for _ in range(n)]
        status: list[str | None] = [None] * n
        notes: list[str | None] = [None] * n

        pending: list[tuple[int, dict[str, Any], list[tuple[int, float]], str]] = []
        for i in range(n):
            # keep the best-scoring entry per distinct region, then cut to n_candidates
            seen, cl = set(), []
            for pos, sc in sorted(short[i], key=lambda c: -c[1]):
                r = int(ref_table.at[pos, ROW])
                if r in seen:
                    continue
                seen.add(r)
                cl.append((pos, sc))
            cl = cl[: self.n_candidates]
            if not cl:
                status[i], notes[i] = Status.NO_CANDIDATE, "no shortlist candidates"
                continue
            item = self._item(i, queries.at[i, "q"], queries.iloc[i], cl, ref_table, reference)
            key = self._key(item)
            cached = self.cache.get(self._cache_ns, key)
            if cached is not None:
                self._apply(i, cached, cl, cands_out, status, notes)
            else:
                pending.append((i, item, cl, key))

        logger.info("[%s] %d queries, %d cached decisions, %d to ask", self.name, n, n - len(pending), len(pending))
        batches = [pending[k : k + self.batch_size] for k in range(0, len(pending), self.batch_size)]

        def run(batch):
            items = [dict(it, item=j) for j, (_, it, _, _) in enumerate(batch)]
            try:
                return batch, self._ask(items), None
            except Exception as exc:  # noqa: BLE001
                logger.warning("[%s] batch failed: %s", self.name, exc)
                return batch, {}, str(exc)

        bar = None
        if self.show_progress and batches:
            from tqdm.auto import tqdm

            bar = tqdm(total=len(batches), desc=self.name, unit="batch")
        with ThreadPoolExecutor(self.max_workers) as ex:
            for batch, decisions, err in ex.map(run, batches):
                for j, (i, _, cl, key) in enumerate(batch):
                    d = decisions.get(j)
                    if d is None:
                        status[i], notes[i] = Status.ERROR, (f"llm error: {err}" if err else "no decision returned")[:300]
                        continue
                    self.cache.set(self._cache_ns, key, d)
                    self._apply(i, d, cl, cands_out, status, notes)
                if bar:
                    bar.update()
        if bar:
            bar.close()
        return UniqueOutput(candidates=cands_out, status=status, notes=notes)

    def _apply(self, i, d, cl, cands_out, status, notes) -> None:
        choice = d.get("choice")
        conf = float(np.clip(d.get("confidence") or 0.0, 0.0, 1.0))
        reason = d.get("reason")
        if choice is None:
            status[i], notes[i] = Status.NO_CANDIDATE, f"llm: none fits ({reason})"[:300]
            return
        if not (1 <= int(choice) <= len(cl)):
            status[i], notes[i] = Status.ERROR, f"llm chose invalid candidate {choice}"
            return
        pos, _ = cl[int(choice) - 1]
        cands_out[i] = [(pos, conf * 100.0)]
        notes[i] = f"llm: {reason}"[:300] if reason else None

    def params(self) -> dict[str, Any]:
        return {**self.llm.params(), "n_candidates": self.n_candidates, "candidate_method": self.candidate_matcher.method,
                "context_cols": self.context_cols, "ref_context_cols": self.ref_context_cols,
                "batch_size": self.batch_size, **super().params()}
