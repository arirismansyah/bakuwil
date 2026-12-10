import json

import pandas as pd
import pytest

from bakuwil import (
    ExactMatcher,
    FuzzyMatcher,
    OutputConfig,
    Pipeline,
    PhoneticMatcher,
    Status,
    compare,
    read_sql_inserts,
    read_table,
    write_table,
)
from bakuwil.cli import main


@pytest.fixture
def places():
    return pd.DataFrame({
        "id": range(9),
        "tempat": ["Bogor", "kotawaringin barat", "Jaksel", "Kab Simeuleu", "Aceh Singkel", "Djakarta Selatan", "", None, "xyz"],
        "n": [5, 3, 2, 1, 1, 1, 1, 1, 2],
    }, index=[f"r{i}" for i in range(9)])


def test_cascade(places, kab_ref, tmp_path):
    out = OutputConfig(tmp_path, formats=("csv", "parquet", "xlsx", "json"), reports=("html", "json", "md", "xlsx"))
    pipe = (Pipeline(reference=kab_ref, column="tempat", weight_col="n", output=out)
            .add(ExactMatcher()).add(FuzzyMatcher("token_set_ratio", threshold=90)).add(PhoneticMatcher(threshold=80)))
    res = pipe.run(places)
    d = res.data
    assert list(d.index) == list(places.index)  # order + index preserved
    assert list(d.columns[:3]) == ["id", "tempat", "n"]
    assert d.loc["r1", "match_step"] == "exact"
    assert d.loc["r4", "match_step"] == "fuzzy"
    assert d.loc["r0", "match_status"] == Status.AMBIGUOUS and pd.isna(d.loc["r0", "match_step"])
    assert d.loc["r6", "match_status"] == Status.EMPTY
    rep = res.report
    assert rep.n_input == 9 and rep.n_matched == sum(rep.matched_by_step.values())
    assert rep.weight_input == 17
    f = rep.funnel()
    assert f["cumulative_matched"].iloc[-1] == rep.n_matched
    for name in ["result.csv", "result.parquet", "result.xlsx", "result.json", "result_unmatched.csv",
                 "report.html", "report.json", "report.md", "report.xlsx", "steps/01_exact_matched.parquet",
                 "steps/02_fuzzy_unmatched.csv"]:
        assert (tmp_path / name).exists(), name
    js = json.loads((tmp_path / "report.json").read_text())
    assert js["n_matched"] == rep.n_matched and len(js["steps"]) == 3
    assert "<html" in (tmp_path / "report.html").read_text()


def test_step_standalone_save_and_remaining(places, kab_ref, tmp_path):
    r = ExactMatcher().match(places, "tempat", kab_ref, weight_col="n")
    paths = r.save(tmp_path / "exact", formats=["csv"], reports=["html", "md"])
    assert all(p.exists() for ps in paths.values() for p in ps)
    nxt = FuzzyMatcher().match(r.remaining, "tempat", kab_ref)
    assert "match_code" in nxt.data and "match_code_ref" not in nxt.data
    assert r.report.weighted_match_rate is not None


def test_timestamped_output_and_column_selection(places, kab_ref, tmp_path):
    out = OutputConfig(tmp_path, formats=("csv",), timestamp=True, columns=("id",), reports=())
    res = Pipeline([ExactMatcher()], reference=kab_ref, column="tempat", output=out).run(places)
    sub = list(tmp_path.iterdir())
    assert len(sub) == 1 and (sub[0] / "result.csv").exists()
    cols = pd.read_csv(sub[0] / "result.csv").columns
    assert "id" in cols and "tempat" not in cols and "match_code" in cols
    assert res.output_paths


def test_compare_with_truth(kab_ref):
    df = pd.DataFrame({"x": ["aceh singkel", "jaksel", "simeulue", "qqq"], "truth": ["1102", "3171", "1101", None]})
    c = compare(df, "x", kab_ref, [ExactMatcher(), FuzzyMatcher("wratio", threshold=85), PhoneticMatcher(threshold=80)], truth_col="truth")
    s = c.summary.set_index("method")
    assert s.loc["fuzzy", "precision"] == 1.0
    assert s.loc["exact", "recall"] < s.loc["fuzzy", "recall"]
    assert c.agreement.loc["exact", "exact"] == 1.0
    assert "methods_agree" in c.data


def test_io_roundtrip_keeps_leading_zeros(tmp_path):
    df = pd.DataFrame({"code": ["0101", "0202"], "name": ["A", "B"]})
    for ext in ["csv", "tsv", "xlsx", "parquet", "feather", "json", "jsonl", "pkl"]:
        p = write_table(df, tmp_path / f"t.{ext}")
        back = read_table(p)
        assert back["code"].tolist() == ["0101", "0202"], ext


def test_sql_inserts(tmp_path):
    sql = tmp_path / "d.sql"
    sql.write_text(
        "INSERT INTO `t` (`id`, `name`, `kode`) VALUES (1, 'O''Brien, Jr', '0101'), (2, NULL, '0202');\n"
        "INSERT INTO t (id, name, kode) VALUES (3, 'a\\'b (x)', '03');\n"
    )
    df = read_sql_inserts(sql)
    assert df.columns.tolist() == ["id", "name", "kode"]
    assert df["name"].tolist() == ["O'Brien, Jr", None, "a'b (x)"]
    assert df["kode"].tolist() == ["0101", "0202", "03"]
    assert df["id"].tolist() == [1, 2, 3]


def test_cli_init_and_run(tmp_path, kab_df):
    assert main(["init", str(tmp_path / "rm.yaml")]) == 0
    kab_df.to_csv(tmp_path / "ref.csv", index=False)
    pd.DataFrame({"place": ["aceh singkel", "jaksel"]}).to_csv(tmp_path / "in.csv", index=False)
    cfg = {
        "input": {"path": "in.csv"}, "column": "place",
        "reference": {"path": "ref.csv", "name_col": "nama", "code_col": "kode", "alias_cols": ["alias"],
                      "normalizer": {"preset": "id_admin"}},
        "steps": [{"type": "exact"}, {"type": "ensemble", "threshold": 80,
                                      "members": [{"type": "fuzzy", "scorer": "wratio", "weight": 2}, {"type": "phonetic"}]}],
        "output": {"dir": "out", "formats": ["csv"], "reports": ["json"]},
    }
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    assert main(["run", str(tmp_path / "cfg.json")]) == 0
    res = pd.read_csv(tmp_path / "out" / "result.csv", dtype=str)
    assert res["match_code"].tolist() == ["1102", "3171"]
