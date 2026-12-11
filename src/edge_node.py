"""Edge-node CPU latency and energy consumption model for security inspection.

Models two inspection modes suitable for resource-constrained IoT/edge nodes:
- ``light``: Lightweight heuristic / quantized static check (low latency & energy,
  lower recall on subtle/low-and-slow threats).
- ``heavy``: Full deep-learning / post-quantum-verified deep inspection pipeline
  (high detection coverage, higher CPU latency & energy cost).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

CheckMode = Literal["light", "heavy"]


@dataclass(frozen=True, slots=True)
class InspectionResult:
    """Telemetry and detection outcome for a single inspected packet."""

    mode: CheckMode
    latency_ms: float
    energy_mj: float
    risk_score: float
    predicted_malicious: bool


@dataclass(frozen=True, slots=True)
class EdgeNodeConfig:
    """Hardware and inference profile parameters for an edge/IoT security node."""

    light_latency_base_ms: float = 2.4
    light_latency_per_kb_ms: float = 0.45
    light_power_mw: float = 420.0

    heavy_latency_base_ms: float = 14.8
    heavy_latency_per_kb_ms: float = 2.65
    heavy_power_mw: float = 1380.0

    # Detection thresholds applied to calibrated posterior risk scores
    detection_threshold: float = 0.52

    # Calibration & noise parameters
    light_noise_std: float = 0.08
    heavy_noise_std: float = 0.03
    light_subtle_bias: float = -0.16


class EdgeSecurityNode:
    """Simulates packet inspection latency, energy (mJ / J), and detection outcomes."""

    def __init__(self, config: EdgeNodeConfig | None = None, seed: int = 101) -> None:
        self.config = config or EdgeNodeConfig()
        self._rng = np.random.default_rng(seed)

    def reset_rng(self, seed: int = 101) -> None:
        """Reset internal RNG state for exact paired comparisons."""
        self._rng = np.random.default_rng(seed)

    def inspect(
        self,
        base_risk: float,
        payload_bytes: int,
        mode: CheckMode,
        threat_family: str = "benign_telemetry",
    ) -> InspectionResult:
        """Execute a light or heavy security check on a single packet."""
        payload_kb = payload_bytes / 1024.0
        cfg = self.config

        if mode == "light":
            jitter = float(self._rng.normal(0.0, 0.25))
            latency_ms = max(0.5, cfg.light_latency_base_ms + cfg.light_latency_per_kb_ms * payload_kb + jitter)
            energy_mj = (cfg.light_power_mw * latency_ms) / 1000.0

            subtle_penalty = cfg.light_subtle_bias if threat_family == "subtle_dga_beacon" else -0.05
            score_noise = float(self._rng.normal(0.0, cfg.light_noise_std))
            risk_score = float(np.clip(base_risk + subtle_penalty + score_noise, 0.0, 1.0))
        elif mode == "heavy":
            jitter = float(self._rng.normal(0.0, 0.85))
            latency_ms = max(1.5, cfg.heavy_latency_base_ms + cfg.heavy_latency_per_kb_ms * payload_kb + jitter)
            energy_mj = (cfg.heavy_power_mw * latency_ms) / 1000.0

            score_noise = float(self._rng.normal(0.0, cfg.heavy_noise_std))
            risk_score = float(np.clip(base_risk + 0.04 + score_noise, 0.0, 1.0))
        else:
            msg = f"Unsupported check mode: {mode}"
            raise ValueError(msg)

        predicted_malicious = risk_score >= cfg.detection_threshold
        return InspectionResult(
            mode=mode,
            latency_ms=latency_ms,
            energy_mj=energy_mj,
            risk_score=risk_score,
            predicted_malicious=predicted_malicious,
        )
