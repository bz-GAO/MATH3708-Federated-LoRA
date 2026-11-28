"""Generate publication-grade Day-2 figures (Dolly 4-way & Cross-Model prior sensitivity).

Figures produced in outputs/figures/day2_v1/:
  fig5_dolly_4way.{png,svg}          - 2-panel: Dolly Val Loss dynamics & 8-task Blind Quality (0-6)
  fig6_cross_model_prior.{png,svg}   - 2-panel: 3-backbone Fed vs Cen gap & per-language prior spread
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs"
FIG_DIR = OUT_ROOT / "figures" / "day2_v1"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.2,
    "xtick.labelsize": 9.2,
    "ytick.labelsize": 9.2,
    "legend.fontsize": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.30,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "svg.fonttype": "none",
})

COLORS = {
    "baseline": "#ADB5BD",
    "local_only": "#6C757D",
    "fedavg": "#0072B2",
    "centralized": "#D55E00",
    "qwen2": "#0072B2",
    "qwen3": "#009E73",
    "smollm2": "#CC79A7",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_fig(fig, stem: str):
    for ext in ("png", "svg"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}")
    plt.close(fig)


def write_csv(name: str, rows: list[dict]):
    if not rows:
        return
    with (FIG_DIR / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fig5_dolly_4way():
    # Panel A: Validation Loss vs Round (Federated vs Centralized; baseline dashed)
    fed_h = load_json(OUT_ROOT / "dolly_federated_s42" / "history.json")
    cen_h = load_json(OUT_ROOT / "dolly_centralized_s42" / "history.json")
    base_test = load_json(OUT_ROOT / "dolly_baseline_eval_s42" / "final_test.json")

    rounds = np.array([int(r["round"]) + 1 for r in fed_h if int(r["round"]) >= 0])
    fed_loss = np.array([float(r["global_eval_loss"]) for r in fed_h if int(r["round"]) >= 0])
    cen_loss = np.array([float(r["global_eval_loss"]) for r in cen_h if int(r["round"]) >= 0])
    base_val0 = float(fed_h[0]["global_eval_loss"])

    # Panel B: Blind Quality Scores (0-6) across 8 categories + Overall
    q3 = load_json(OUT_ROOT / "judge_s42" / "quality.json")
    ql = load_json(OUT_ROOT / "judge_local_s42" / "quality.json")

    cats = [
        ("information_extraction", "Info\nExtract"),
        ("classification", "Classif."),
        ("general_qa", "General\nQA"),
        ("closed_qa", "Closed\nQA"),
        ("summarization", "Summar."),
        ("creative_writing", "Creative\n(n=575)"),
        ("brainstorming", "Brain-\nstorm"),
        ("open_qa", "Open\nQA"),
    ]
    short_labels = [s for _, s in cats] + ["Overall\n(n=240)"]

    def get_scores(run_obj):
        vals = [run_obj["by_category"][k] for k, _ in cats]
        vals.append(run_obj["mean_quality_0_to_6"])
        return np.array(vals)

    s_base = get_scores(q3["runs"]["baseline"])
    s_loc = get_scores(ql["runs"]["local_only"])
    s_fed = get_scores(q3["runs"]["federated"])
    s_cen = get_scores(q3["runs"]["centralized"])

    csv_rows = []
    for i, (k, _) in enumerate(cats + [("overall", "Overall")]):
        csv_rows.append({
            "category": k,
            "baseline_0_6": round(float(s_base[i]), 4),
            "local_only_0_6": round(float(s_loc[i]), 4),
            "federated_0_6": round(float(s_fed[i]), 4),
            "centralized_0_6": round(float(s_cen[i]), 4),
        })
    write_csv("fig5_dolly_4way_quality.csv", csv_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Panel A
    ax1.axhline(base_val0, color=COLORS["baseline"], ls=":", lw=1.4, label=f"Untrained Baseline ({base_val0:.3f})")
    ax1.plot(rounds, cen_loss, "-s", color=COLORS["centralized"], lw=2.0, ms=5, label="Centralized LoRA")
    ax1.plot(rounds, fed_loss, "-o", color=COLORS["fedavg"], lw=2.2, ms=5.2, label="Federated LoRA (FedAvg)")

    ax1.annotate(
        f"Cen min: {cen_loss[2]:.3f} (R3)\nthen overfits -> {cen_loss[-1]:.3f}",
        xy=(3, cen_loss[2]),
        xytext=(3.6, 2.070),
        fontsize=8.3,
        color=COLORS["centralized"],
        arrowprops=dict(arrowstyle="->", color=COLORS["centralized"], lw=1.0, connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7F2", ec=COLORS["centralized"], lw=0.75, alpha=0.95),
    )
    ax1.annotate(
        f"FedAvg monotonic\n({fed_loss[-1]:.3f} at R10)",
        xy=(10, fed_loss[-1]),
        xytext=(5.2, 2.036),
        fontsize=8.3,
        color=COLORS["fedavg"],
        arrowprops=dict(arrowstyle="->", color=COLORS["fedavg"], lw=1.0, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.28", fc="#F2F8FC", ec=COLORS["fedavg"], lw=0.75, alpha=0.95),
    )

    ax1.set_title("(a) Dolly Validation Loss vs. Round (seed 42)")
    ax1.set_xlabel("Communication Round / Epoch")
    ax1.set_ylabel("Validation Loss (Lower is Better)")
    ax1.set_xticks(range(1, 11))
    ax1.set_ylim(1.995, 2.118)
    ax1.grid(True)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    # Panel B
    x = np.arange(len(short_labels))
    w = 0.20
    ax2.bar(x - 1.5 * w, s_base, w, color=COLORS["baseline"], alpha=0.88, label=f"Untrained ({s_base[-1]:.2f})")
    ax2.bar(x - 0.5 * w, s_loc, w, color=COLORS["local_only"], alpha=0.88, label=f"Local-only ({s_loc[-1]:.2f})")
    ax2.bar(x + 0.5 * w, s_fed, w, color=COLORS["fedavg"], alpha=0.94, label=f"Federated / FedAvg ({s_fed[-1]:.2f})")
    ax2.bar(x + 1.5 * w, s_cen, w, color=COLORS["centralized"], alpha=0.88, label=f"Centralized ({s_cen[-1]:.2f})")

    # Highlight Overall Federated winner & small-client creative_writing gain
    ax2.text(x[-1] + 0.5 * w, s_fed[-1] + 0.08, f"{s_fed[-1]:.2f}", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold", color=COLORS["fedavg"])
    ax2.text(x[5] + 0.5 * w, s_fed[5] + 0.08, "+0.40\nvs loc", ha="center", va="bottom",
             fontsize=7.6, fontweight="bold", color=COLORS["fedavg"])
    ax2.text(x[0] + 0.5 * w, s_fed[0] + 0.08, "+0.70\nvs loc", ha="center", va="bottom",
             fontsize=7.6, fontweight="bold", color=COLORS["fedavg"])

    ax2.axvline(7.5, color="#BBBBBB", ls=":", lw=1.1)
    ax2.set_title("(b) Dolly Blind LLM-Judge Quality (0–6 Scale, 240 Frozen Prompts)")
    ax2.set_ylabel("Mean Blind Quality Score (0–6, Higher is Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.4)
    ax2.set_ylim(2.0, 5.15)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=8.3)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig5_dolly_4way")


def fig6_cross_model_prior():
    models = [
        ("SmolLM2\n0.135B", "massive_smollm2_135m_federated_s42", "massive_smollm2_135m_centralized_s42", "#CC79A7", "-^"),
        ("Qwen2\n0.5B", "massive_federated_s42", "massive_centralized_s42", "#0072B2", "-o"),
        ("Qwen3\n0.6B", "massive_qwen3_federated_s42", "massive_qwen3_centralized_s42", "#009E73", "-s"),
        ("Llama-3.2\n1.2B", "massive_llama32_1b_federated_s42", "massive_llama32_1b_centralized_s42", "#E69F00", "-D"),
        ("Gemma-2\n2.6B", "massive_gemma2_2b_federated_s42", "massive_gemma2_2b_centralized_s42", "#7B3294", "-P"),
    ]

    fed_macros, cen_macros = [], []
    fed_per_lang = []
    csv_rows = []

    for label, f_run, c_run, _, _ in models:
        fd = load_json(OUT_ROOT / f_run / "final_test.json")
        cd = load_json(OUT_ROOT / c_run / "final_test.json")
        fm, cm = fd["macro_accuracy"] * 100.0, cd["macro_accuracy"] * 100.0
        fed_macros.append(fm)
        cen_macros.append(cm)
        langs = [fd["clients"][str(i)]["accuracy"] * 100.0 for i in range(4)]
        fed_per_lang.append(langs)
        csv_rows.append({
            "backbone": label.replace("\n", " "),
            "fed_macro_acc": round(fm, 3),
            "cen_macro_acc": round(cm, 3),
            "gap_fed_minus_cen": round(fm - cm, 3),
            "fed_test_loss": round(fd["loss"], 4),
            "cen_test_loss": round(cd["loss"], 4),
            "fed_en": round(langs[0], 3),
            "fed_zh": round(langs[1], 3),
            "fed_fr": round(langs[2], 3),
            "fed_ja": round(langs[3], 3),
            "fed_en_minus_ja": round(langs[0] - langs[3], 3),
            "fed_upload_mb_per_client_round": round(fd["communication"]["upload_bytes"] / 1e6 / 40.0, 2),
        })
    write_csv("fig6_cross_model_prior.csv", csv_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: Fed vs Cen across all 5 backbones (ordered by scale 0.135B -> 2.6B)
    x = np.arange(len(models))
    w = 0.34
    ax1.bar(x - w / 2, fed_macros, w, color=COLORS["fedavg"], alpha=0.92, label="Federated LoRA (FedAvg)")
    ax1.bar(x + w / 2, cen_macros, w, color=COLORS["centralized"], alpha=0.88, label="Centralized LoRA")

    for i in range(len(models)):
        ax1.text(x[i] - w / 2, fed_macros[i] + 0.5, f"{fed_macros[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=COLORS["fedavg"])
        ax1.text(x[i] + w / 2, cen_macros[i] + 0.5, f"{cen_macros[i]:.1f}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=COLORS["centralized"])
        gap = fed_macros[i] - cen_macros[i]
        gap_color = "#009E73" if gap >= -0.6 else "#A50F15"
        top_y = max(fed_macros[i], cen_macros[i]) + 3.2
        ax1.text(x[i], top_y, f"{gap:+.2f}%", ha="center", va="bottom", fontsize=8.0,
                 fontweight="bold", color=gap_color,
                 bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=gap_color, lw=0.8))

    ax1.axvline(0.5, color="#BBBBBB", ls=":", lw=1.1)
    ax1.set_title("(a) MASSIVE Scaling Spectrum Across 5 Backbones (seed 42)")
    ax1.set_ylabel("Official Test Macro Accuracy (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=8.8)
    ax1.set_ylim(55, 96)
    ax1.grid(axis="y")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    # Panel B: Per-language profile under Federated LoRA for all 5 backbones
    lang_labels = ["en-US", "zh-CN", "fr-FR", "ja-JP"]
    lx = np.arange(4)
    for idx, (label, _, _, color, style) in enumerate(models):
        vals = fed_per_lang[idx]
        spread = vals[0] - vals[3]
        short_name = label.replace("\n", " ")
        ax2.plot(lx, vals, style, color=color, lw=2.0, ms=5.8,
                 label=f"{short_name} (spread {spread:.1f}%)")

    ax2.annotate(
        "0.135B weak prior:\n16.9% cross-lingual drop",
        xy=(3, fed_per_lang[0][3] + 0.8),
        xytext=(1.55, 71.0),
        fontsize=8.2,
        color="#CC79A7",
        arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.1, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.26", fc="#FDF4FA", ec="#CC79A7", lw=0.8, alpha=0.95),
    )

    ax2.set_title("(b) Federated LoRA Per-Language Profile (0.135B -> 2.6B)")
    ax2.set_xlabel("Language Client")
    ax2.set_ylabel("Official Test Accuracy (%)")
    ax2.set_xticks(lx)
    ax2.set_xticklabels(lang_labels)
    ax2.set_ylim(52, 93)
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#DDDDDD", fontsize=8.0)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig6_cross_model_prior")


def main():
    fig5_dolly_4way()
    fig6_cross_model_prior()
    print(f"Generated Day-2 figures + CSVs in {FIG_DIR}")


if __name__ == "__main__":
    main()
