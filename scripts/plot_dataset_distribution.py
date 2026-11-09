"""Plot saved public metadata; language selection follows the MASSIVE config.

Optional plotting dependencies: matplotlib and pyyaml. No network or GPU use.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    metadata = json.loads((root / "docs/data_statistics/published_counts.json").read_text())
    config = yaml.safe_load((root / "configs/a100_massive.yaml").read_text())
    languages = config["data"]["languages"]
    by_language = {row["locale"]: row for row in metadata["massive"]["rows"]}
    counts = [by_language[language]["train"] for language in languages]
    shares = [100 * count / sum(counts) for count in counts]
    dolly = metadata["dolly"]["rows"]

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.6), gridspec_kw={"height_ratios": [1.4, 1]})
    fig.subplots_adjust(left=.26, right=.96, bottom=.17, top=.87, hspace=.65)
    ax = axes[0]
    ax.barh([row["category"] for row in dolly], [row["share_pct"] for row in dolly], color="#3478a5")
    ax.invert_yaxis()
    ax.set_xlim(0, max(row["share_pct"] for row in dolly) * 1.3)
    ax.set_xlabel("Share of all Dolly records (%)")
    ax.set_title(f"Dolly: {len(dolly)} task groups\n{metadata['dolly']['num_examples']:,} published records", loc="left", fontsize=12)
    for i, row in enumerate(dolly):
        ax.text(row["share_pct"] + .4, i, f"{row['share_pct']:.2f}%  ({row['count']:,})", va="center", fontsize=9)

    ax = axes[1]
    ax.barh(languages, shares, color="#299b82")
    ax.invert_yaxis()
    ax.set_xlim(0, max(shares) * 1.5)
    ax.set_xlabel("Share within selected locales (%)")
    ax.set_title(f"MASSIVE: {len(languages)} selected language clients\nPublished train records before filtering", loc="left", fontsize=12)
    for i, (share, count) in enumerate(zip(shares, counts)):
        ax.text(share + .5, i, f"{share:.2f}%  ({count:,})", va="center", fontsize=9)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Published distribution before project filtering", fontsize=14, x=.26, ha="left", y=.98)
    fig.text(.26, .085, "Per MASSIVE locale: 11,514 train + 2,033 dev + 2,974 test.", fontsize=8)
    date = metadata["checked_at_utc"][:10]
    fig.text(.26, .05, f"Published metadata, checked {date}; raw/post-filter counts not audited.", fontsize=8, color="#555555")
    out = root / "docs/figures"
    out.mkdir(exist_ok=True)
    for suffix in ("png", "svg"):
        path = out / f"dataset_client_distribution.{suffix}"
        fig.savefig(path, dpi=160)
        if suffix == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
