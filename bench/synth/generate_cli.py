"""Generate the synthetic corpus (synthetic-v0).

    python -m bench.synth.generate --total 600 --sessions 30 --out bench/synth/data

Not an evaluation set: see the module docstring in ``generate.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from bench.synth.generate import build_corpus, export  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--total", type=int, default=600)
    parser.add_argument("--sessions", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--out", type=Path, default=Path("bench/synth/data"))
    args = parser.parse_args(argv)

    sessions = build_corpus(total=args.total, sessions=args.sessions, seed=args.seed)
    files = export(sessions, args.out)

    fact_count = sum(len(s.facts) for s in sessions)
    anchors = sum(len(s.anchors) for s in sessions)
    print(f"sessions : {len(sessions)}")
    print(f"facts    : {fact_count}")
    print(f"anchored : {anchors}")
    print(f"acks     : {sum(s.acknowledgements for s in sessions)}")
    print(f"eval set : {files['eval_set']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())