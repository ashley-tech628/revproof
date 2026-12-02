"""Render README figures from reviewed, versioned development metrics.

This script reads only the V42 dev50 figure data. It does not access gold_test
or regenerate model predictions. It is optional documentation tooling.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research" / "v42_dev50_figure_data.json"
OUTPUT = ROOT / "docs" / "figures" / "v42_dev50_update_rouge.svg"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    data = json.loads(DATA.read_text(encoding="utf-8"))
    conditions = data["conditions"]
    assert len(conditions) == 3
    assert all(condition["step"] == 1500 for condition in conditions[:2])
    assert all(condition["max_input_tokens"] == 1536 for condition in conditions[1:])

    metrics = [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"),
               ("rougeLsum", "ROUGE-Lsum")]
    labels = [name for _, name in metrics]
    x = np.arange(len(metrics))
    width = 0.24
    colors = ["#8da4bd", "#2374ab", "#e28743"]

    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=150)
    for j, condition in enumerate(conditions):
        values = [condition[key] for key, _ in metrics]
        bars = ax.bar(x + (j - 1) * width, values, width,
                      label=condition["label"], color=colors[j],
                      edgecolor="#1b2935", linewidth=0.35)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

    ax.set_title("V42 checkpoint study · fixed 50 silver development articles",
                 fontsize=12, loc="left", weight="bold")
    ax.set_ylabel("UpdateROUGE F1 × 100")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 49)
    ax.grid(axis="y", color="#d9e2ea", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12),
              ncol=3, frameon=False, fontsize=8)
    fig.text(0.11, 0.01,
             "Dev exact: 2/50 → 2/50 → 3/50. Context changes at step 1500; training changes at 1536 tokens.",
             fontsize=8, color="#44596a")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, format="svg", bbox_inches="tight", facecolor="white")
    # Matplotlib inserts trailing spaces into multiline SVG path data.
    svg = OUTPUT.read_text(encoding="utf-8")
    OUTPUT.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n",
                      encoding="utf-8")
    fig.savefig(OUTPUT.with_suffix(".png"), format="png", dpi=180,
                bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
