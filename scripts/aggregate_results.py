"""Collect LIBERO eval summaries across seeds into the paper's Table 1 format.

    python scripts/aggregate_results.py runs

Looks for runs/eval_<encoder>_<tag>_s<seed>/summary.json and prints a markdown
table with mean success and a 95% confidence interval (t-distribution over seeds).
Paste the output into experiments/log.md, then into Table 1 of the paper.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def success(entry) -> float:
    """eval_policy_all reports pc_success (0 to 100); fall back to avg success fields if renamed."""
    for key in ("pc_success", "success_rate", "avg_success"):
        if isinstance(entry, dict) and key in entry:
            value = float(entry[key])
            return value * 100 if value <= 1.0 and key != "pc_success" else value
    raise KeyError(f"no success field in {entry}")


def main(root: str = "runs") -> None:
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for summary in Path(root).glob("eval_*_s*/summary.json"):
        name = re.sub(r"_s\d+$", "", summary.parent.name.removeprefix("eval_"))
        data = json.loads(summary.read_text())
        for suite in SUITES:
            if suite in data:
                scores[name][suite].append(success(data[suite]))

    def fmt(xs: list[float]) -> str:
        if not xs:
            return "n/a"
        m = float(np.mean(xs))
        if len(xs) < 2:
            return f"{m:.1f}"
        half = stats.t.ppf(0.975, len(xs) - 1) * np.std(xs, ddof=1) / np.sqrt(len(xs))
        return f"{m:.1f} ± {half:.1f}"

    print("| Encoder | Spatial | Object | Goal | Long | Average | Seeds |")
    print("|---|---|---|---|---|---|---|")
    for name, per_suite in sorted(scores.items()):
        n = min(len(v) for v in per_suite.values())
        avg = [float(np.mean([per_suite[s][i] for s in SUITES if s in per_suite])) for i in range(n)]
        cells = [fmt(per_suite.get(s, [])) for s in SUITES]
        print(f"| {name} | " + " | ".join(cells) + f" | {fmt(avg)} | {n} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
