"""Step and pipeline reports: summary statistics rendered as JSON, Markdown, HTML or Excel."""

from __future__ import annotations

import datetime as _dt
import html
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .result import Cols, Status, StepResult

SCORE_BINS = [0, 50, 60, 70, 80, 90, 95, 100]
SCORE_LABELS = ["0-50", "50-60", "60-70", "70-80", "80-90", "90-95", "95-100"]


def _weights(df: pd.DataFrame, weight_col: str | None) -> pd.Series | None:
    if not weight_col or weight_col not in df.columns:
        return None
    return pd.to_numeric(df[weight_col], errors="coerce").fillna(0)


def score_distribution(scores: pd.Series, weights: pd.Series | None = None) -> pd.DataFrame:
    """Binned score distribution with percentages and cumulative percentages."""
    s = pd.to_numeric(scores, errors="coerce")
    mask = s.notna()
    binned = pd.cut(s[mask].clip(0, 100), bins=SCORE_BINS, labels=SCORE_LABELS, include_lowest=True)
    counts = binned.value_counts().reindex(SCORE_LABELS, fill_value=0)
    out = pd.DataFrame({"bin": SCORE_LABELS, "count": counts.values})
    total = out["count"].sum()
    out["pct"] = (out["count"] / total * 100).round(2) if total else 0.0
    out["cum_pct_from_top"] = out["pct"][::-1].cumsum()[::-1].round(2)
    if weights is not None:
        w = weights[mask].groupby(binned, observed=False).sum().reindex(SCORE_LABELS, fill_value=0)
        out["weight"] = w.values
    return out


@dataclass
class StepReport:
    step: str
    method: str
    column: str | None
    n_input: int
    n_matched: int
    n_unmatched: int
    match_rate: float
    status_counts: dict[str, int]
    n_unique_queries: int | None = None
    weight_input: float | None = None
    weight_matched: float | None = None
    weighted_match_rate: float | None = None
    score_stats: dict[str, float] = field(default_factory=dict)
    score_distribution: list[dict[str, Any]] = field(default_factory=list)
    top_unmatched: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_result(cls, res: StepResult, top_n: int = 25) -> "StepReport":
        df = res.data
        status = df[Cols.STATUS] if Cols.STATUS in df else pd.Series([], dtype=object)
        matched = status == Status.MATCHED
        w = _weights(df, res.weight_col)
        scores = pd.to_numeric(df.get(Cols.SCORE, pd.Series(dtype=float)), errors="coerce")
        s_m = scores[matched].dropna()
        stats = {}
        if len(s_m):
            stats = {
                "matched_mean": round(float(s_m.mean()), 3),
                "matched_median": round(float(s_m.median()), 3),
                "matched_min": round(float(s_m.min()), 3),
                "matched_p10": round(float(s_m.quantile(0.10)), 3),
            }
        s_all = scores.dropna()
        if len(s_all):
            stats["all_mean"] = round(float(s_all.mean()), 3)
        dist = score_distribution(scores, w).to_dict("records") if len(s_all) else []

        top = []
        col = res.column if res.column in df.columns else None
        if col is not None and (~matched).any():
            um = df.loc[~matched]
            if w is not None:
                g = w[~matched].groupby(um[col].astype(str)).agg(["size", "sum"]).sort_values("sum", ascending=False)
                top = [{"value": k, "rows": int(r["size"]), "weight": float(r["sum"])} for k, r in g.head(top_n).iterrows()]
            else:
                vc = um[col].astype(str).value_counts().head(top_n)
                top = [{"value": k, "rows": int(v)} for k, v in vc.items()]

        rep = cls(
            step=res.step,
            method=res.method,
            column=res.column,
            n_input=int(len(df)),
            n_matched=int(matched.sum()),
            n_unmatched=int((~matched).sum()),
            match_rate=round(float(matched.mean()) if len(df) else 0.0, 6),
            status_counts={str(k): int(v) for k, v in status.value_counts().items()},
            n_unique_queries=res.extra.get("n_unique_queries"),
            score_stats=stats,
            score_distribution=dist,
            top_unmatched=top,
            elapsed_sec=round(res.elapsed, 3),
            params=_jsonable(res.params),
            extra=_jsonable({k: v for k, v in res.extra.items() if k != "n_unique_queries"}),
        )
        if w is not None:
            rep.weight_input = float(w.sum())
            rep.weight_matched = float(w[matched].sum())
            rep.weighted_match_rate = round(rep.weight_matched / rep.weight_input, 6) if rep.weight_input else 0.0
        return rep

    # ------------------------------------------------------------------ renderers
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_frame(self) -> pd.DataFrame:
        d = {k: v for k, v in self.to_dict().items() if not isinstance(v, (list, dict))}
        d.update({f"status_{k}": v for k, v in self.status_counts.items()})
        return pd.DataFrame([d])

    def to_json(self, path: str | os.PathLike | None = None) -> str:
        txt = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str)
        if path:
            _write_text(path, txt)
        return txt

    def to_markdown(self, path: str | os.PathLike | None = None) -> str:
        txt = "\n".join(_step_md(self, level=1))
        if path:
            _write_text(path, txt)
        return txt

    def to_html(self, path: str | os.PathLike | None = None, title: str | None = None) -> str:
        txt = _html_page(title or f"bakuwil – {self.step}", [self], funnel=None, meta={})
        if path:
            _write_text(path, txt)
        return txt

    def _repr_html_(self) -> str:  # notebooks
        return _step_html(self)


@dataclass
class PipelineReport:
    steps: list[StepReport]
    n_input: int
    n_matched: int
    match_rate: float
    final_status_counts: dict[str, int]
    matched_by_step: dict[str, int]
    weight_input: float | None = None
    weight_matched: float | None = None
    weighted_match_rate: float | None = None
    elapsed_sec: float = 0.0
    created_at: str = field(default_factory=lambda: _dt.datetime.now().isoformat(timespec="seconds"))
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def build(cls, final: pd.DataFrame, steps: list[StepReport], elapsed: float,
              weight_col: str | None = None, meta: dict | None = None) -> "PipelineReport":
        status = final[Cols.STATUS]
        matched = status == Status.MATCHED
        by_step = final.loc[matched, Cols.STEP].value_counts()
        order = [s.step for s in steps]
        rep = cls(
            steps=steps,
            n_input=int(len(final)),
            n_matched=int(matched.sum()),
            match_rate=round(float(matched.mean()) if len(final) else 0.0, 6),
            final_status_counts={str(k): int(v) for k, v in status.value_counts().items()},
            matched_by_step={s: int(by_step.get(s, 0)) for s in order},
            elapsed_sec=round(elapsed, 3),
            meta=_jsonable(meta or {}),
        )
        w = _weights(final, weight_col)
        if w is not None:
            rep.weight_input = float(w.sum())
            rep.weight_matched = float(w[matched].sum())
            rep.weighted_match_rate = round(rep.weight_matched / rep.weight_input, 6) if rep.weight_input else 0.0
        return rep

    def funnel(self) -> pd.DataFrame:
        rows, cum = [], 0
        for s in self.steps:
            cum += s.n_matched
            rows.append({
                "step": s.step, "method": s.method, "input": s.n_input, "matched": s.n_matched,
                "step_rate_pct": round(s.match_rate * 100, 2),
                "cumulative_matched": cum,
                "cumulative_rate_pct": round(cum / self.n_input * 100, 2) if self.n_input else 0.0,
                "remaining": s.n_unmatched, "elapsed_sec": s.elapsed_sec,
                **({"weight_matched": s.weight_matched} if s.weight_matched is not None else {}),
            })
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["funnel"] = self.funnel().to_dict("records")
        return d

    def to_json(self, path: str | os.PathLike | None = None) -> str:
        txt = json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str)
        if path:
            _write_text(path, txt)
        return txt

    def to_markdown(self, path: str | os.PathLike | None = None) -> str:
        lines = ["# bakuwil report", "", f"_Generated {self.created_at}_", ""]
        lines += [f"- **Records:** {self.n_input:,}", f"- **Matched:** {self.n_matched:,} ({self.match_rate:.2%})"]
        if self.weighted_match_rate is not None:
            lines.append(f"- **Weighted matched:** {self.weight_matched:,.0f} / {self.weight_input:,.0f} ({self.weighted_match_rate:.2%})")
        lines += [f"- **Elapsed:** {self.elapsed_sec:.1f}s", "", "## Funnel", "", _df_md(self.funnel()), "",
                  "## Final status", "", _df_md(pd.DataFrame(list(self.final_status_counts.items()), columns=["status", "rows"])), ""]
        for s in self.steps:
            lines += _step_md(s, level=2) + [""]
        txt = "\n".join(lines)
        if path:
            _write_text(path, txt)
        return txt

    def to_html(self, path: str | os.PathLike | None = None, title: str = "bakuwil report") -> str:
        txt = _html_page(title, self.steps, funnel=self, meta=self.meta)
        if path:
            _write_text(path, txt)
        return txt

    def to_excel(self, path: str | os.PathLike) -> Path:
        from ._utils import optional_import

        optional_import("openpyxl", "excel")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(path) as xw:
            self.funnel().to_excel(xw, sheet_name="funnel", index=False)
            pd.DataFrame(list(self.final_status_counts.items()), columns=["status", "rows"]).to_excel(xw, sheet_name="final_status", index=False)
            pd.concat([s.to_frame() for s in self.steps], ignore_index=True).to_excel(xw, sheet_name="steps", index=False)
            dist = [pd.DataFrame(s.score_distribution).assign(step=s.step) for s in self.steps if s.score_distribution]
            if dist:
                pd.concat(dist, ignore_index=True).to_excel(xw, sheet_name="score_distribution", index=False)
            top = [pd.DataFrame(s.top_unmatched).assign(step=s.step) for s in self.steps if s.top_unmatched]
            if top:
                pd.concat(top, ignore_index=True).to_excel(xw, sheet_name="top_unmatched", index=False)
        return path

    def save(self, directory: str | os.PathLike, formats: Iterable[str] = ("html", "json", "md"), stem: str = "report") -> list[Path]:
        directory = Path(directory)
        out = []
        for f in formats:
            f = f.lower()
            p = directory / f"{stem}.{ {'markdown': 'md', 'excel': 'xlsx'}.get(f, f) }"
            if f == "html":
                self.to_html(p)
            elif f == "json":
                self.to_json(p)
            elif f in ("md", "markdown"):
                self.to_markdown(p)
            elif f in ("xlsx", "excel"):
                self.to_excel(p)
            else:
                raise ValueError(f"Unknown report format {f!r}")
            out.append(p)
        return out

    def _repr_html_(self) -> str:
        return _html_body(self.steps, self)


# --------------------------------------------------------------------------- rendering helpers
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def _write_text(path, txt: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(txt, encoding="utf-8")


def _df_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in r.values) + " |")
    return "\n".join(lines)


def _step_md(s: StepReport, level: int) -> list[str]:
    h = "#" * level
    lines = [f"{h} Step `{s.step}` ({s.method})", "",
             f"- Column: `{s.column}`", f"- Input: {s.n_input:,}",
             f"- Matched: {s.n_matched:,} ({s.match_rate:.2%})", f"- Unmatched: {s.n_unmatched:,}",
             f"- Elapsed: {s.elapsed_sec:.2f}s"]
    if s.n_unique_queries is not None:
        lines.append(f"- Unique queries: {s.n_unique_queries:,}")
    if s.weighted_match_rate is not None:
        lines.append(f"- Weighted match rate: {s.weighted_match_rate:.2%}")
    if s.params:
        lines.append(f"- Params: `{json.dumps(s.params, default=str)}`")
    lines += ["", "**Status**", "", _df_md(pd.DataFrame(list(s.status_counts.items()), columns=["status", "rows"]))]
    if s.score_distribution:
        lines += ["", "**Score distribution**", "", _df_md(pd.DataFrame(s.score_distribution))]
    for title, tbl in _extra_tables(s.extra):
        lines += ["", f"**{title}**", "", _df_md(tbl)]
    if s.top_unmatched:
        lines += ["", "**Most frequent unmatched values**", "", _df_md(pd.DataFrame(s.top_unmatched))]
    return lines


_CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
main{max-width:1100px;margin:0 auto;padding:28px}
h1{font-size:24px;margin:0 0 4px} h2{font-size:18px;margin:28px 0 10px} h3{font-size:15px;margin:18px 0 8px}
.muted{color:#667085;font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:16px 0}
.card{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:14px}
.card .k{font-size:12px;color:#667085;text-transform:uppercase;letter-spacing:.04em}
.card .v{font-size:22px;font-weight:600;margin-top:4px;font-variant-numeric:tabular-nums}
section.step{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:16px 18px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:13px;margin:6px 0 10px}
th,td{padding:6px 8px;border-bottom:1px solid #eef0f3;text-align:left;vertical-align:top}
th{background:#fafbfc;font-weight:600;color:#475467}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.bar{height:10px;background:#2f6fde;border-radius:3px;min-width:1px}
.bar.g{background:#12a150}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:800px){.grid2{grid-template-columns:1fr}}
code{background:#f2f4f7;padding:1px 5px;border-radius:4px;font-size:12px}
"""


def _e(v: Any) -> str:
    return html.escape(str(v))


def _num(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return _e(v)


def _table(df: pd.DataFrame, bar_col: str | None = None, bar_max: float | None = None, green: bool = False) -> str:
    if df.empty:
        return "<p class='muted'>(none)</p>"
    head = "".join(f"<th>{_e(c)}</th>" for c in df.columns) + ("<th></th>" if bar_col else "")
    mx = bar_max or (float(df[bar_col].max()) if bar_col and len(df) else 0) or 1
    rows = []
    for _, r in df.iterrows():
        tds = "".join(f"<td class='{'n' if isinstance(v, (int, float, np.number)) else ''}'>{_num(v)}</td>" for v in r.values)
        if bar_col:
            w = max(0.0, float(r[bar_col]) / mx * 100) if mx else 0
            bar = f"<div class='bar{' g' if green else ''}' style='width:{w:.1f}%'></div>" if w > 0 else ""
            tds += f"<td style='width:30%'>{bar}</td>"
        rows.append(f"<tr>{tds}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _extra_tables(extra: dict) -> list[tuple[str, pd.DataFrame]]:
    """Render ``{"validation": {"geo_check": {"consistent": 9, ...}}}``-style extras as tables."""
    out = []
    for key, val in (extra or {}).items():
        if not isinstance(val, dict) or not val:
            continue
        if all(isinstance(v, dict) and v and all(isinstance(x, (int, float)) for x in v.values()) for v in val.values()):
            for sub, counts in val.items():
                out.append((f"{key.replace('_', ' ').capitalize()}: {sub}",
                            pd.DataFrame(list(counts.items()), columns=["value", "rows"])))
    return out


def _meta_html(meta: dict) -> str:
    bits = []
    if meta.get("pipeline"):
        bits.append(f"Pipeline <code>{_e(meta['pipeline'])}</code>")
    if meta.get("steps"):
        bits.append("Steps " + " → ".join(f"<code>{_e(x)}</code>" for x in meta["steps"]))
    if meta.get("default_column"):
        bits.append(f"Column <code>{_e(meta['default_column'])}</code>")
    if meta.get("reference"):
        bits.append(f"Reference <code>{_e(meta['reference'])}</code>")
    rest = {k: v for k, v in meta.items() if k not in ("pipeline", "steps", "default_column", "reference")}
    bits += [f"{_e(k)} <code>{_e(v)}</code>" for k, v in rest.items()]
    return " · ".join(bits)


def _step_html(s: StepReport) -> str:
    status = pd.DataFrame(list(s.status_counts.items()), columns=["status", "rows"])
    parts = [f"<section class='step'><h3>Step <code>{_e(s.step)}</code> · {_e(s.method)}</h3>",
             "<div class='cards'>",
             f"<div class='card'><div class='k'>Input</div><div class='v'>{s.n_input:,}</div></div>",
             f"<div class='card'><div class='k'>Matched</div><div class='v'>{s.n_matched:,}</div></div>",
             f"<div class='card'><div class='k'>Match rate</div><div class='v'>{s.match_rate:.1%}</div></div>",
             f"<div class='card'><div class='k'>Elapsed</div><div class='v'>{s.elapsed_sec:.1f}s</div></div>"]
    if s.weighted_match_rate is not None:
        parts.append(f"<div class='card'><div class='k'>Weighted rate</div><div class='v'>{s.weighted_match_rate:.1%}</div></div>")
    parts.append("</div>")
    meta = f"Column <code>{_e(s.column)}</code>"
    if s.n_unique_queries is not None:
        meta += f" · {s.n_unique_queries:,} unique queries"
    if s.params:
        meta += f" · params <code>{_e(json.dumps(s.params, default=str))}</code>"
    parts.append(f"<p class='muted'>{meta}</p><div class='grid2'><div><b>Status</b>{_table(status, 'rows')}</div>")
    if s.score_distribution:
        dist = pd.DataFrame(s.score_distribution)
        parts.append(f"<div><b>Score distribution</b>{_table(dist, 'count', green=True)}</div>")
    else:
        parts.append("<div></div>")
    parts.append("</div>")
    for title, tbl in _extra_tables(s.extra):
        parts.append(f"<b>{_e(title)}</b>{_table(tbl, tbl.columns[-1])}")
    if s.top_unmatched:
        top = pd.DataFrame(s.top_unmatched)
        parts.append(f"<b>Most frequent unmatched values</b>{_table(top, 'weight' if 'weight' in top else 'rows')}")
    parts.append("</section>")
    return "".join(parts)


def _html_body(steps: list[StepReport], pipe: PipelineReport | None) -> str:
    parts = []
    if pipe is not None:
        parts += ["<div class='cards'>",
                  f"<div class='card'><div class='k'>Records</div><div class='v'>{pipe.n_input:,}</div></div>",
                  f"<div class='card'><div class='k'>Matched</div><div class='v'>{pipe.n_matched:,}</div></div>",
                  f"<div class='card'><div class='k'>Match rate</div><div class='v'>{pipe.match_rate:.1%}</div></div>"]
        if pipe.weighted_match_rate is not None:
            parts.append(f"<div class='card'><div class='k'>Weighted rate</div><div class='v'>{pipe.weighted_match_rate:.1%}</div></div>")
        parts += [f"<div class='card'><div class='k'>Elapsed</div><div class='v'>{pipe.elapsed_sec:.1f}s</div></div>", "</div>",
                  "<h2>Funnel</h2>", _table(pipe.funnel(), "cumulative_rate_pct", bar_max=100, green=True),
                  "<h2>Final status</h2>",
                  _table(pd.DataFrame(list(pipe.final_status_counts.items()), columns=["status", "rows"]), "rows")]
        if pipe.meta:
            parts.append(f"<p class='muted'>{_meta_html(pipe.meta)}</p>")
        parts.append("<h2>Steps</h2>")
    parts += [_step_html(s) for s in steps]
    return "".join(parts)


def _html_page(title: str, steps: list[StepReport], funnel: PipelineReport | None, meta: dict) -> str:
    created = funnel.created_at if funnel else _dt.datetime.now().isoformat(timespec="seconds")
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{_e(title)}</title>"
            f"<meta name='viewport' content='width=device-width,initial-scale=1'><style>{_CSS}</style></head>"
            f"<body><main><h1>{_e(title)}</h1><div class='muted'>Generated {created} by bakuwil</div>"
            f"{_html_body(steps, funnel)}</main></body></html>")
