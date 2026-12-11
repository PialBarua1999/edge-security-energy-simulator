"""Entry point for running paired edge security vs. energy simulations.

Evaluates Always-Heavy vs. Adaptive-Threshold across Poisson arrival rates
(``rate_lambda``), computes latency/energy savings, malicious detection
coverage, AUROC, F1-score, FPR, and Expected Calibration Error (ECE), prints a
summary table, saves ``results/metrics_summary.csv``, and generates
``results/tradeoff_plot.png``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.edge_node import EdgeNodeConfig, EdgeSecurityNode
from src.scheduler import (
    AdaptiveConfig,
    AdaptiveThresholdScheduler,
    AlwaysHeavyScheduler,
    SimulationRecord,
    run_scheduler_simulation,
)
from src.traffic_gen import generate_poisson_traffic


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC-AUC via the Mann-Whitney U statistic without external deps."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (len(pos) * len(neg)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def summarize_records(records: list[SimulationRecord]) -> dict[str, float]:
    """Compute security, calibration, latency, and energy metrics."""
    y_true = np.array([1 if r.is_malicious else 0 for r in records], dtype=np.int64)
    y_pred = np.array([1 if r.predicted_malicious else 0 for r in records], dtype=np.int64)
    y_score = np.array([r.risk_score for r in records], dtype=np.float64)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    coverage_pct = (tp / max(1, int(np.sum(y_true == 1)))) * 100.0
    fpr_pct = (fp / max(1, int(np.sum(y_true == 0)))) * 100.0
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall / max(1e-12, precision + recall)) * 100.0

    mean_latency_ms = float(np.mean([r.latency_ms for r in records]))
    total_energy_j = float(np.sum([r.energy_mj for r in records]) / 1000.0)
    heavy_share_pct = float(np.mean([1.0 if r.mode == "heavy" else 0.0 for r in records]) * 100.0)

    return {
        "mean_latency_ms": mean_latency_ms,
        "total_energy_j": total_energy_j,
        "coverage_pct": coverage_pct,
        "fpr_pct": fpr_pct,
        "f1_pct": f1,
        "auroc": compute_auroc(y_true, y_score),
        "ece": compute_ece(y_true, y_score),
        "heavy_share_pct": heavy_share_pct,
    }


def main() -> None:
    rates = [20.0, 40.0, 60.0, 80.0, 100.0, 120.0]
    num_packets = 2400
    base_seed = 2026

    node_cfg = EdgeNodeConfig()
    # Tuned to achieve ~30-40% latency/energy savings under moderate-to-high load
    # while preserving strong malicious detection coverage on elevated-risk traffic.
    adaptive_cfg = AdaptiveConfig(
        load_threshold_hz=95.0,
        energy_pressure_threshold=0.92,
        risk_bypass_threshold=0.42,
        window_size=32,
        energy_budget_mj_per_window=540.0,
    )

    rows: list[dict[str, float]] = []
    for idx, lam in enumerate(rates):
        seed = base_seed + idx * 17
        packets = generate_poisson_traffic(
            rate_lambda=lam,
            num_packets=num_packets,
            seed=seed,
            malicious_ratio=0.15,
        )

        node_heavy = EdgeSecurityNode(config=node_cfg, seed=101)
        heavy_recs = run_scheduler_simulation(packets, node_heavy, AlwaysHeavyScheduler(), node_seed=101)
        heavy_stats = summarize_records(heavy_recs)

        node_adapt = EdgeSecurityNode(config=node_cfg, seed=101)
        adapt_sched = AdaptiveThresholdScheduler(config=adaptive_cfg)
        adapt_recs = run_scheduler_simulation(packets, node_adapt, adapt_sched, node_seed=101)
        adapt_stats = summarize_records(adapt_recs)

        latency_savings_pct = (
            (heavy_stats["mean_latency_ms"] - adapt_stats["mean_latency_ms"])
            / heavy_stats["mean_latency_ms"]
            * 100.0
        )
        energy_savings_pct = (
            (heavy_stats["total_energy_j"] - adapt_stats["total_energy_j"])
            / heavy_stats["total_energy_j"]
            * 100.0
        )

        rows.append(
            {
                "rate_lambda": lam,
                "heavy_latency_ms": heavy_stats["mean_latency_ms"],
                "adapt_latency_ms": adapt_stats["mean_latency_ms"],
                "latency_savings_pct": latency_savings_pct,
                "heavy_energy_j": heavy_stats["total_energy_j"],
                "adapt_energy_j": adapt_stats["total_energy_j"],
                "energy_savings_pct": energy_savings_pct,
                "heavy_coverage_pct": heavy_stats["coverage_pct"],
                "adapt_coverage_pct": adapt_stats["coverage_pct"],
                "coverage_delta_pct": adapt_stats["coverage_pct"] - heavy_stats["coverage_pct"],
                "heavy_fpr_pct": heavy_stats["fpr_pct"],
                "adapt_fpr_pct": adapt_stats["fpr_pct"],
                "heavy_f1_pct": heavy_stats["f1_pct"],
                "adapt_f1_pct": adapt_stats["f1_pct"],
                "heavy_auroc": heavy_stats["auroc"],
                "adapt_auroc": adapt_stats["auroc"],
                "heavy_ece": heavy_stats["ece"],
                "adapt_ece": adapt_stats["ece"],
                "adapt_heavy_share_pct": adapt_stats["heavy_share_pct"],
            }
        )

    df = pd.DataFrame(rows)
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "metrics_summary.csv"
    df.to_csv(csv_path, index=False)

    print("=== Edge Security vs. Energy Simulation Summary ===")
    print(
        df[
            [
                "rate_lambda",
                "latency_savings_pct",
                "energy_savings_pct",
                "heavy_coverage_pct",
                "adapt_coverage_pct",
                "adapt_fpr_pct",
                "adapt_ece",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), dpi=220)
    fig.patch.set_facecolor("white")

    c_heavy = "#1D3557"
    c_adapt = "#2A9D8F"
    c_accent = "#E76F51"

    ax = axes[0, 0]
    ax.plot(df["rate_lambda"], df["heavy_latency_ms"], "o--", color=c_heavy, lw=2, label="Always-Heavy")
    ax.plot(df["rate_lambda"], df["adapt_latency_ms"], "s-", color=c_adapt, lw=2.2, label="Adaptive-Threshold")
    ax.set_title("(a) Mean CPU Inspection Latency", fontweight="bold", loc="left")
    ax.set_xlabel("Poisson Arrival Rate λ (packets/s)")
    ax.set_ylabel("Latency (ms/packet)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=False)

    ax = axes[0, 1]
    ax.plot(df["rate_lambda"], df["heavy_energy_j"], "o--", color=c_heavy, lw=2, label="Always-Heavy")
    ax.plot(df["rate_lambda"], df["adapt_energy_j"], "s-", color=c_adapt, lw=2.2, label="Adaptive-Threshold")
    ax.set_title("(b) Cumulative Edge Energy Consumption", fontweight="bold", loc="left")
    ax.set_xlabel("Poisson Arrival Rate λ (packets/s)")
    ax.set_ylabel("Total Energy (J)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=False)

    ax = axes[1, 0]
    x = np.arange(len(df))
    w = 0.36
    ax.bar(x - w / 2, df["latency_savings_pct"], width=w, color=c_adapt, label="Latency Savings (%)")
    ax.bar(x + w / 2, df["energy_savings_pct"], width=w, color=c_accent, label="Energy Savings (%)")
    ax.axhspan(30.0, 40.0, color="#F4A261", alpha=0.18, label="Target Reduction Band (30–40%)")
    ax.set_title("(c) Relative Latency & Energy Reduction", fontweight="bold", loc="left")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r)}" for r in df["rate_lambda"]])
    ax.set_xlabel("Poisson Arrival Rate λ (packets/s)")
    ax.set_ylabel("Reduction vs. Always-Heavy (%)")
    ax.set_ylim(0, max(55, float(df[["latency_savings_pct", "energy_savings_pct"]].max().max()) + 10))
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    ax = axes[1, 1]
    ax.plot(df["rate_lambda"], df["heavy_coverage_pct"], "o--", color=c_heavy, lw=2, label="Always-Heavy")
    ax.plot(df["rate_lambda"], df["adapt_coverage_pct"], "s-", color=c_adapt, lw=2.2, label="Adaptive-Threshold")
    ax.set_title("(d) Malicious Detection Coverage", fontweight="bold", loc="left")
    ax.set_xlabel("Poisson Arrival Rate λ (packets/s)")
    ax.set_ylabel("Detection Coverage / Recall (%)")
    ax.set_ylim(50, 102)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(frameon=False)

    fig.suptitle(
        "Edge Security vs. Energy Trade-Off Under Poisson IoT Traffic (Python 3.15.2)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    plot_path = results_dir / "tradeoff_plot.png"
    fig.savefig(plot_path, dpi=220)
    plt.close(fig)
    print(f"Saved metrics to {csv_path} and plot to {plot_path}")


if __name__ == "__main__":
    main()
