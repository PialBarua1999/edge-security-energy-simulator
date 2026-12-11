# Edge Security vs. Energy Simulator

A reproducible, Python 3.15.2-targeted simulation framework for evaluating **system-level latency, energy (mJ / J), calibration, and malicious detection trade-offs** under dynamic security-inference scheduling on resource-constrained Edge/IoT nodes.

## Research Context & Literature Grounding

Two empirical realities shape modern Edge/IoT security engineering:

1. **Algorithmic vs. System-Level Trade-Offs**: Deep-learning and explainable security pipelines—such as **NIOM-DGA** (*Computers & Security*, Oct. 2025) and SHAP-attributed intrusion detectors—deliver strong detection accuracy and interpretability, yet invoking full-depth models on every packet at constrained Edge/IoT nodes inflates CPU latency, joule/millijoule energy consumption, and carbon overhead.
2. **Post-Quantum & Edge Security Constraints**: As highlighted in *Enhancing Edge-Based Consumer Electronics Devices and IoT Ecosystem With Post-Quantum Cryptosystem* (*IEEE Transactions on Consumer Electronics*, Nov. 2025, Vol. 72, Issue 1), future-resilient cryptographic and security protocols must be co-evaluated alongside quantitative latency, compute, and energy budgets.

This prototype bridges that gap by dynamically adapting inspection depth (`light` vs. `heavy`) according to recent Poisson arrival load, sliding-window energy pressure, and packet `base_risk`.

## Repository Layout

```text
edge-security-energy-simulator/
├── src/
│   ├── traffic_gen.py      # Deterministic Poisson IoT packet & risk-profile generator
│   ├── edge_node.py        # Edge-node CPU latency (ms) & energy (mJ / J) model
│   └── scheduler.py        # Always-Heavy vs. Adaptive-Threshold schedulers
├── run_sim.py              # Paired simulation runner, metrics, CSV & plot generator
├── results/
│   ├── metrics_summary.csv # Quantitative comparison across Poisson arrival rates
│   └── tradeoff_plot.png   # 2x2 Latency, Energy, Savings & Coverage figure
└── README.md               # Literature context, methodology & manuscript guide
```

## Quick Start (Python 3.15.2, VS Code)

```bash
python --version          # Verify Python 3.15.2+
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install numpy pandas matplotlib
python run_sim.py
```

## Methodology & Reproducibility

- **Paired Deterministic Evaluation**: Both `AlwaysHeavyScheduler` and `AdaptiveThresholdScheduler` consume identical Poisson packet streams (`src/traffic_gen.py`) and identical `EdgeSecurityNode` RNG draws (`src/edge_node.py`), isolating scheduling effects from sampling variance.
- **Threat Families**: Packets include `benign_telemetry`, `subtle_dga_beacon` (low-and-slow DGA/beaconing where `light` inspection suffers a recall penalty), `protocol_anomaly`, and `high_severity_exploit`.
- **Metrics Reported**: Mean CPU Latency (ms/packet), Cumulative Energy (J), Relative Latency/Energy Savings (%), Malicious Detection Coverage / Recall (%), False Positive Rate (FPR, %), F1-score (%), AUROC, and Expected Calibration Error (ECE).

## Manuscript & Paper-Writing Guidance

When drafting a Q1 journal or conference submission from this codebase:

- **System Model Section**: Formalize the Poisson arrival process $\lambda$, payload-dependent service time $L_m(b)$, instantaneous power $P_m$, and sliding-window energy pressure ratio $\rho_t$.
- **Ablation & Sensitivity Analysis**: Vary `risk_bypass_threshold`, `load_threshold_hz`, and `energy_budget_mj_per_window` across multi-seed confidence intervals (e.g., 95% bootstrap CIs).
- **Threat-Stratified Reporting**: Break down recall separately for `subtle_dga_beacon` versus `high_severity_exploit` to substantiate where `light` downgrades occur.
- **Hardware Calibration**: Replace analytical power/latency constants in `EdgeNodeConfig` with measured RAPL/INA219 traces from target ARM Cortex-A/Edge-TPU hardware.

## References

- Usman, M. et al. *NIOM-DGA*. *Computers & Security*, Oct. 2025.
- Usman, M. et al. *Enhancing Edge-Based Consumer Electronics Devices and IoT Ecosystem With Post-Quantum Cryptosystem*. *IEEE Transactions on Consumer Electronics*, Vol. 72, Issue 1, Nov. 2025.
