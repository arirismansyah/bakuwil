"""Command-line interface: ``bakuwil run | init | bps | convert``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def _cmd_run(a: argparse.Namespace) -> int:
    from .config import pipeline_from_config
    from .io import read_table

    pipe, data = pipeline_from_config(a.config)
    if a.input:
        data = read_table(a.input)
    if data is None:
        print("No input data: set 'input' in the config or pass --input", file=sys.stderr)
        return 2
    if a.output:
        from .output import OutputConfig

        pipe.output = (pipe.output or OutputConfig()).with_(dir=a.output, _resolved=None)
    res = pipe.run(data)
    r = res.report
    print(f"Matched {r.n_matched:,}/{r.n_input:,} ({r.match_rate:.2%}) in {r.elapsed_sec:.1f}s")
    print(r.funnel().to_string(index=False))
    if pipe.output is not None:
        print(f"Output written to {pipe.output.path}")
    return 0


def _cmd_init(a: argparse.Namespace) -> int:
    from .config import EXAMPLE_CONFIG

    p = Path(a.path)
    if p.exists() and not a.force:
        print(f"{p} exists (use --force to overwrite)", file=sys.stderr)
        return 1
    p.write_text(EXAMPLE_CONFIG, encoding="utf-8")
    print(f"Wrote example config to {p}")
    return 0


def _cmd_bps(a: argparse.Namespace) -> int:
    from .io import write_table
    from .sources import BPSKodeRelasi

    c = BPSKodeRelasi(periode_bps=a.periode_bps, periode_dagri=a.periode_dagri,
                      cache_dir=None if a.no_cache else a.cache_dir, max_workers=a.workers)
    if a.bps_cmd == "periods":
        print(c.periods().to_string(index=False))
        return 0
    df = c.fetch(a.level, parents=a.parent or None, wide=not a.long)
    if a.out:
        for o in a.out:
            write_table(df, o)
            print(f"Wrote {len(df):,} rows to {o}")
    else:
        print(df.head(20).to_string(index=False))
        print(f"... {len(df):,} rows (use -o to save)")
    return 0


def _cmd_convert(a: argparse.Namespace) -> int:
    from .io import read_table, write_table

    df = read_table(a.src)
    write_table(df, a.dst)
    print(f"Wrote {len(df):,} rows to {a.dst}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    p = argparse.ArgumentParser(prog="bakuwil", description="Match place names to your own region reference data.")
    p.add_argument("--version", action="version", version=f"bakuwil {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="log progress")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a pipeline from a YAML/JSON config")
    r.add_argument("config")
    r.add_argument("--input", help="override the config's input file")
    r.add_argument("--output", help="override the output directory")
    r.set_defaults(fn=_cmd_run)

    i = sub.add_parser("init", help="write an example pipeline config")
    i.add_argument("path", nargs="?", default="bakuwil.yaml")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=_cmd_init)

    b = sub.add_parser("bps", help="BPS <-> Kemendagri region code bridging (sig.bps.go.id)")
    b.add_argument("bps_cmd", choices=["periods", "fetch"])
    b.add_argument("--level", default="desa", help="prov | kab | kec | desa")
    b.add_argument("--parent", action="append", help="restrict to BPS code(s), repeatable")
    b.add_argument("--periode-bps", default="2025_1")
    b.add_argument("--periode-dagri", default="2025")
    b.add_argument("--long", action="store_true", help="long format (all levels stacked)")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--cache-dir", default="~/.cache/bakuwil/bps")
    b.add_argument("--no-cache", action="store_true")
    b.add_argument("-o", "--out", action="append", help="output file(s); format from extension")
    b.set_defaults(fn=_cmd_bps)

    c = sub.add_parser("convert", help="convert a table between formats")
    c.add_argument("src")
    c.add_argument("dst")
    c.set_defaults(fn=_cmd_convert)
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    return a.fn(a)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
