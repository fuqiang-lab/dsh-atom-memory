"""用真实记忆库样本评测（说明书 §12.3）。

    python -W ignore bench/evaluate.py

样本来自本机真实记忆库，抽取脚本见 ``bench/extract_real_fixture.py``。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from bench.harness import build_bench  # noqa: E402
from bench.metrics import evaluate  # noqa: E402


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bench = build_bench(Path(tmp))
        try:
            report = evaluate(bench)
        finally:
            bench.ams.close()  # Windows：先关库再回收临时目录
    for key, value in report.items():
        print(f"{key:28s} {value:.4f}" if isinstance(value, float) else f"{key:28s} {value}")


if __name__ == "__main__":
    main()
