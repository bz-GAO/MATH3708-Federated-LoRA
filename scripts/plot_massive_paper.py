"""Generate publication-grade MASSIVE figures (PNG + SVG + source CSVs).

Figures produced in outputs/figures/massive_v1/:
  fig1_massive_dynamics.{png,svg}       - 2-panel: Val Macro Acc & Val Loss vs Round (3-seed mean +/- std)
  fig2_massive_per_language.{png,svg}   - Grouped bar chart across 4 languages + Macro Avg (test set)
  fig3_massive_pareto.{png,svg}         - Accuracy vs Cumulative Upload Payload (log-x Pareto frontier)
  fig4_massive_comm_curves.{png,svg}    - Validation Macro Acc vs Cumulative Upload Payload (ablations)
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / "outputs"
FIG_DIR = OUT_ROOT / "figures" / "massive_v1"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Academic paper rcParams (NeurIPS / ACL clean aesthetic)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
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
    "fedavg": "#0072B2",      # Royal blue
    "centralized": "#D55E00", # Vermilion
    "local_only": "#6C757D",  # Slate gray
    "int8": "#009E73",        # Bluish green
    "ffa": "#7B3294",         # Purple
    "fedprox": "#E69F00",     # Amber
    "fullft": "#A50F15",      # Deep crimson (reference)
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


def get_history_series(run_name: str):
    hist = load_json(OUT_ROOT / run_name / "history.json")
    # round -1 is initial, 0..9 are rounds 1..10
    rounds, accs, losses, up_mb = [], [], [], []
    for row in hist:
        r = int(row["round"]) + 1  # 0..10
        rounds.append(r)
        accs.append(float(row["macro_accuracy"]) * 100.0)
        loss_val = row.get("global_eval_loss")
        if loss_val is None:
            loss_val = row.get("mean_local_eval_loss")
        losses.append(float(loss_val) if loss_val is not None else float("nan"))
        up_mb.append(float(row["cumulative_budget"]["upload_bytes"]) / 1e6)
    return np.array(rounds), np.array(accs), np.array(losses), np.array(up_mb)


def fig1_dynamics():
    fed_runs = [get_history_series(f"massive_federated_s{s}") for s in (42, 43, 44)]
    cen_runs = [get_history_series(f"massive_centralized_s{s}") for s in (42, 43, 44)]
    loc_r, loc_acc, loc_loss, _ = get_history_series("massive_local_s42")

    rounds = fed_runs[0][0]  # 0..10
    # Slice rounds 1..10 for cleaner y-axis (round 0 is random head ~1.5% / loss ~11.3)
    idx = rounds >= 1
    x = rounds[idx]

    fed_acc_m = np.mean([r[1][idx] for r in fed_runs], axis=0)
    fed_acc_s = np.std([r[1][idx] for r in fed_runs], axis=0, ddof=1)
    cen_acc_m = np.mean([r[1][idx] for r in cen_runs], axis=0)
    cen_acc_s = np.std([r[1][idx] for r in cen_runs], axis=0, ddof=1)

    fed_loss_m = np.mean([r[2][idx] for r in fed_runs], axis=0)
    fed_loss_s = np.std([r[2][idx] for r in fed_runs], axis=0, ddof=1)
    cen_loss_m = np.mean([r[2][idx] for r in cen_runs], axis=0)
    cen_loss_s = np.std([r[2][idx] for r in cen_runs], axis=0, ddof=1)

    # Export CSV
    csv_rows = []
    for i, rnd in enumerate(x):
        csv_rows.append({
            "round": int(rnd),
            "fed_acc_mean": round(float(fed_acc_m[i]), 4),
            "fed_acc_std": round(float(fed_acc_s[i]), 4),
            "cen_acc_mean": round(float(cen_acc_m[i]), 4),
            "cen_acc_std": round(float(cen_acc_s[i]), 4),
            "local_acc_s42": round(float(loc_acc[idx][i]), 4),
            "fed_loss_mean": round(float(fed_loss_m[i]), 4),
            "fed_loss_std": round(float(fed_loss_s[i]), 4),
            "cen_loss_mean": round(float(cen_loss_m[i]), 4),
            "cen_loss_std": round(float(cen_loss_s[i]), 4),
            "local_loss_s42": round(float(loc_loss[idx][i]), 4),
        })
    write_csv("fig1_massive_dynamics.csv", csv_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1))

    # Panel A: Validation Macro Accuracy
    ax1.plot(x, cen_acc_m, "-s", color=COLORS["centralized"], lw=2.0, ms=5, label="Centralized LoRA (3 seeds)")
    ax1.fill_between(x, cen_acc_m - cen_acc_s, cen_acc_m + cen_acc_s, color=COLORS["centralized"], alpha=0.16)

    ax1.plot(x, fed_acc_m, "-o", color=COLORS["fedavg"], lw=2.2, ms=5.2, label="Federated LoRA / FedAvg (3 seeds)")
    ax1.fill_between(x, fed_acc_m - fed_acc_s, fed_acc_m + fed_acc_s, color=COLORS["fedavg"], alpha=0.18)

    ax1.plot(x, loc_acc[idx], "--^", color=COLORS["local_only"], lw=1.8, ms=4.8, label="Local-only LoRA (seed 42)")

    ax1.set_title("(a) Validation Macro Accuracy vs. Round")
    ax1.set_xlabel("Communication Round / Epoch")
    ax1.set_ylabel("Validation Macro Accuracy (%)")
    ax1.set_xticks(range(1, 11))
    ax1.set_ylim(15, 89)
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    # Panel B: Validation Loss (implicit regularization & overfitting contrast)
    ax2.plot(x, cen_loss_m, "-s", color=COLORS["centralized"], lw=2.0, ms=5, label="Centralized LoRA (3 seeds)")
    ax2.fill_between(x, cen_loss_m - cen_loss_s, cen_loss_m + cen_loss_s, color=COLORS["centralized"], alpha=0.16)

    ax2.plot(x, fed_loss_m, "-o", color=COLORS["fedavg"], lw=2.2, ms=5.2, label="Federated LoRA / FedAvg (3 seeds)")
    ax2.fill_between(x, fed_loss_m - fed_loss_s, fed_loss_m + fed_loss_s, color=COLORS["fedavg"], alpha=0.18)

    ax2.plot(x, loc_loss[idx], "--^", color=COLORS["local_only"], lw=1.8, ms=4.8, label="Local-only LoRA (seed 42)")

    # Annotate Centralized overfitting inflection at Round 2
    ax2.annotate(
        f"Centralized min: {cen_loss_m[1]:.2f} (R2)\nthen overfits -> {cen_loss_m[-1]:.2f} (R10)",
        xy=(2, cen_loss_m[1]),
        xytext=(3.2, 2.35),
        fontsize=8.5,
        color=COLORS["centralized"],
        arrowprops=dict(arrowstyle="->", color=COLORS["centralized"], lw=1.1, connectionstyle="arc3,rad=0.15"),
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7F2", ec=COLORS["centralized"], lw=0.7, alpha=0.95),
    )
    ax2.annotate(
        f"FedAvg stays calibrated\n({fed_loss_m[-1]:.2f} at R10)",
        xy=(10, fed_loss_m[-1]),
        xytext=(5.4, 0.25),
        fontsize=8.5,
        color=COLORS["fedavg"],
        arrowprops=dict(arrowstyle="->", color=COLORS["fedavg"], lw=1.1, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.3", fc="#F2F8FC", ec=COLORS["fedavg"], lw=0.7, alpha=0.95),
    )

    ax2.set_title("(b) Validation Cross-Entropy Loss vs. Round")
    ax2.set_xlabel("Communication Round / Epoch")
    ax2.set_ylabel("Validation Loss (Lower is Better)")
    ax2.set_xticks(range(1, 11))
    ax2.set_ylim(0.0, 4.2)
    ax2.grid(True)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#DDDDDD")

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_massive_dynamics")


def fig2_per_language():
    langs = ["en-US", "zh-CN", "fr-FR", "ja-JP"]
    labels = ["en-US", "zh-CN", "fr-FR", "ja-JP", "Macro Avg"]

    fed_tests = [load_json(OUT_ROOT / f"massive_federated_s{s}" / "final_test.json") for s in (42, 43, 44)]
    cen_tests = [load_json(OUT_ROOT / f"massive_centralized_s{s}" / "final_test.json") for s in (42, 43, 44)]
    loc_test = load_json(OUT_ROOT / "massive_local_s42" / "final_test.json")

    def extract(tests):
        mat = []
        for t in tests:
            row = [t["clients"][str(i)]["accuracy"] * 100.0 for i in range(4)]
            row.append(t["macro_accuracy"] * 100.0)
            mat.append(row)
        mat = np.array(mat)
        return mat.mean(axis=0), (mat.std(axis=0, ddof=1) if len(tests) > 1 else np.zeros(5))

    fed_m, fed_s = extract(fed_tests)
    cen_m, cen_s = extract(cen_tests)
    loc_m, _ = extract([loc_test])

    csv_rows = []
    for i, lb in enumerate(labels):
        csv_rows.append({
            "language": lb,
            "local_only_s42": round(float(loc_m[i]), 3),
            "fedavg_mean": round(float(fed_m[i]), 3),
            "fedavg_std": round(float(fed_s[i]), 3),
            "centralized_mean": round(float(cen_m[i]), 3),
            "centralized_std": round(float(cen_s[i]), 3),
            "fed_gain_over_local": round(float(fed_m[i] - loc_m[i]), 3),
        })
    write_csv("fig2_massive_per_language.csv", csv_rows)

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    b1 = ax.bar(x - w, loc_m, w, color=COLORS["local_only"], alpha=0.85, label="Local-only LoRA (seed 42)")
    b2 = ax.bar(x, fed_m, w, yerr=fed_s, capsize=3.5, color=COLORS["fedavg"], alpha=0.92,
                error_kw=dict(lw=1.1, ecolor="#1B365D"), label="Federated LoRA / FedAvg (3 seeds)")
    b3 = ax.bar(x + w, cen_m, w, yerr=cen_s, capsize=3.5, color=COLORS["centralized"], alpha=0.88,
                error_kw=dict(lw=1.1, ecolor="#7A2E00"), label="Centralized LoRA (3 seeds)")

    # Annotate gain of Federated over Local-only directly above FedAvg bars
    for i in range(len(labels)):
        gain = fed_m[i] - loc_m[i]
        ax.text(
            x[i], fed_m[i] + fed_s[i] + 0.35,
            f"+{gain:.1f}%",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COLORS["fedavg"],
        )

    ax.axvline(3.5, color="#BBBBBB", ls=":", lw=1.0)
    ax.set_title("MASSIVE Official Test Accuracy by Language Client (60 Intent Classes)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(75, 88.2)
    ax.grid(axis="y")
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD")
    fig.text(
        0.01, -0.02,
        "Note: Untrained random 60-class head achieves 1.51% macro accuracy (omitted from y-axis for readability). "
        "Blue labels indicate FedAvg gain over Local-only.",
        fontsize=8.2, color="#555555",
    )

    fig.tight_layout()
    save_fig(fig, "fig2_massive_per_language")


def fig3_pareto():
    # Gather seed=42 ablations + 3-seed FedAvg/Centralized references
    # Explicit data-coordinate label positions for zero overlap
    items = [
        ("Int8 + EF (upload_bits=8)", "massive_fed_int8_s42", COLORS["int8"], "D", (52, 83.82)),
        ("FedAvg (FP32 LoRA)", "massive_federated_s42", COLORS["fedavg"], "o", (750, 83.82)),
        ("FedProx (mu=0.01)", "massive_fedprox_s42", COLORS["fedprox"], "s", (750, 82.25)),
        ("FFA-LoRA (freeze A)", "massive_fed_ffa_s42", COLORS["ffa"], "P", (55, 81.25)),
    ]

    csv_rows = []
    fig, ax = plt.subplots(figsize=(8.6, 4.6))

    for label, run_name, color, marker, xy_text in items:
        d = load_json(OUT_ROOT / run_name / "final_test.json")
        up_mb = d["communication"]["upload_bytes"] / 1e6
        dn_mb = d["communication"]["download_bytes"] / 1e6
        acc = d["macro_accuracy"] * 100.0
        loss = d["loss"]
        csv_rows.append({
            "method": label,
            "upload_mb": round(up_mb, 2),
            "download_mb": round(dn_mb, 2),
            "total_comm_mb": round(up_mb + dn_mb, 2),
            "test_macro_acc": round(acc, 3),
            "test_loss": round(loss, 4),
        })
        ax.scatter(up_mb, acc, s=115, color=color, marker=marker, zorder=6, edgecolors="white", linewidths=0.9)
        ax.annotate(
            f"{label}\n({up_mb:.1f} MB, {acc:.2f}%, loss {loss:.2f})",
            xy=(up_mb, acc),
            xytext=xy_text,
            textcoords="data",
            fontsize=8.3,
            color="#222222",
            zorder=7,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=color, lw=0.9, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.0, shrinkA=2, shrinkB=5),
        )

    # Reference lines: Centralized (3-seed mean) & Local-only (s42)
    cen_3 = np.mean([load_json(OUT_ROOT / f"massive_centralized_s{s}" / "final_test.json")["macro_accuracy"] * 100.0 for s in (42, 43, 44)])
    loc_acc = load_json(OUT_ROOT / "massive_local_s42" / "final_test.json")["macro_accuracy"] * 100.0

    ax.axhline(cen_3, color=COLORS["centralized"], ls="--", lw=1.3, alpha=0.85, zorder=2)
    ax.text(2800, cen_3 + 0.13, f"Centralized Upper Bound (3-seed): {cen_3:.2f}%\n(raw text leaves clients)",
            fontsize=8.3, color=COLORS["centralized"], va="bottom")

    ax.axhline(loc_acc, color=COLORS["local_only"], ls=":", lw=1.4, alpha=0.9, zorder=2)
    ax.text(55, loc_acc + 0.12, f"Local-only Lower Bound (0 MB comm): {loc_acc:.2f}%",
            fontsize=8.3, color=COLORS["local_only"], va="bottom")

    # Theoretical Full-FT FedAvg vertical reference (~79,200 MB = 79.2 GB)
    full_ft_mb = 79200.0
    ax.axvline(full_ft_mb, color=COLORS["fullft"], ls="-.", lw=1.3, alpha=0.8, zorder=2)
    ax.annotate(
        "Theoretical Full-FT FedAvg\n(~79.2 GB upload, 223x FedLoRA)",
        xy=(full_ft_mb, 81.2),
        xytext=(3800, 80.85),
        fontsize=8.3,
        color=COLORS["fullft"],
        arrowprops=dict(arrowstyle="->", color=COLORS["fullft"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF5F5", ec=COLORS["fullft"], lw=0.75, alpha=0.95),
    )

    write_csv("fig3_massive_pareto.csv", csv_rows)

    ax.set_xscale("log")
    ax.set_xlim(42, 140000)
    ax.set_ylim(79.4, 84.65)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    ax.set_title("MASSIVE Quality vs. Uplink Communication Trade-off (Log Scale)")
    ax.set_xlabel("Cumulative Uplink Payload across 10 Rounds (MB, Log Scale; Lower is Better)")
    ax.set_ylabel("Official Test Macro Accuracy (%)")
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.12)

    fig.tight_layout()
    save_fig(fig, "fig3_massive_pareto")


def fig4_comm_curves():
    runs = [
        ("Int8 + EF (upload_bits=8)", "massive_fed_int8_s42", COLORS["int8"], "-D"),
        ("FFA-LoRA (freeze A)", "massive_fed_ffa_s42", COLORS["ffa"], "-P"),
        ("FedAvg (FP32 LoRA)", "massive_federated_s42", COLORS["fedavg"], "-o"),
        ("FedProx (mu=0.01)", "massive_fedprox_s42", COLORS["fedprox"], "--s"),
    ]

    csv_rows = []
    fig, ax = plt.subplots(figsize=(8.2, 4.3))

    for label, run_name, color, style in runs:
        rounds, accs, losses, up_mb = get_history_series(run_name)
        idx = rounds >= 1
        ax.plot(up_mb[idx], accs[idx], style, color=color, lw=2.0, ms=5.0, label=label)
        for r, a, l, u in zip(rounds[idx], accs[idx], losses[idx], up_mb[idx]):
            csv_rows.append({
                "method": label,
                "round": int(r),
                "cumulative_upload_mb": round(float(u), 3),
                "val_macro_acc": round(float(a), 4),
                "val_loss": round(float(l), 4),
            })

    write_csv("fig4_massive_comm_curves.csv", csv_rows)

    # Highlight 80-90 MB budget comparison
    ax.axvline(88.7, color="#888888", ls=":", lw=1.0)
    ax.annotate(
        "At ~89 MB uplink:\nInt8 reaches 83.0% (R10)\nvs. FedAvg 75% (R2-R3)",
        xy=(88.7, 83.0),
        xytext=(125, 62),
        fontsize=8.5,
        color="#222222",
        arrowprops=dict(arrowstyle="->", color=COLORS["int8"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", fc="#F2FBF7", ec=COLORS["int8"], lw=0.8, alpha=0.95),
    )

    ax.set_title("MASSIVE Communication Efficiency: Validation Accuracy vs. Uplink Payload (seed 42)")
    ax.set_xlabel("Cumulative Uplink Payload (MB; Transport Headers Excluded)")
    ax.set_ylabel("Validation Macro Accuracy (%)")
    ax.set_xlim(0, 375)
    ax.set_ylim(12, 88)
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#DDDDDD")

    fig.tight_layout()
    save_fig(fig, "fig4_massive_comm_curves")


def main():
    fig1_dynamics()
    fig2_per_language()
    fig3_pareto()
    fig4_comm_curves()
    print(f"Generated 4 MASSIVE figures + CSVs in {FIG_DIR}")


if __name__ == "__main__":
    main()
