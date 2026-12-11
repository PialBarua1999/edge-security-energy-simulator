"""Scheduling policies for edge security inference depth adaptation.

Compares:
- ``AlwaysHeavyScheduler``: Baseline policy executing ``heavy`` inspection on every packet.
- ``AdaptiveThresholdScheduler``: Load- and energy-aware policy that routes low-risk
  packets to ``light`` inspection during elevated arrival rates or energy pressure,
  while preserving ``heavy`` inspection for high-risk packets or normal load.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol

from src.edge_node import CheckMode, EdgeSecurityNode, InspectionResult
from src.traffic_gen import Packet


@dataclass(slots=True)
class SimulationRecord:
    """Per-packet simulation trace for metric computation and calibration analysis."""

    packet_id: int
    arrival_time_s: float
    is_malicious: bool
    base_risk: float
    threat_family: str
    mode: CheckMode
    latency_ms: float
    energy_mj: float
    risk_score: float
    predicted_malicious: bool


class SecurityScheduler(Protocol):
    """Protocol implemented by edge security scheduling policies."""

    name: str

    def select_mode(self, packet: Packet, recent_rate_hz: float, energy_pressure: float) -> CheckMode:
        """Choose the inspection depth for an incoming packet."""


class AlwaysHeavyScheduler:
    """Baseline scheduler that unconditionally runs heavy security inspection."""

    name = "Always-Heavy"

    def select_mode(self, packet: Packet, recent_rate_hz: float, energy_pressure: float) -> CheckMode:
        return "heavy"


@dataclass
class AdaptiveConfig:
    """Thresholds controlling dynamic downgrade to light inspection."""

    load_threshold_hz: float = 48.0
    energy_pressure_threshold: float = 0.55
    risk_bypass_threshold: float = 0.56
    window_size: int = 32
    energy_budget_mj_per_window: float = 540.0


class AdaptiveThresholdScheduler:
    """Dynamic scheduler balancing latency/energy savings against threat coverage."""

    name = "Adaptive-Threshold"

    def __init__(self, config: AdaptiveConfig | None = None) -> None:
        self.config = config or AdaptiveConfig()
        self._recent_arrivals: deque[float] = deque(maxlen=self.config.window_size)
        self._recent_energies: deque[float] = deque(maxlen=self.config.window_size)

    def reset(self) -> None:
        """Clear sliding window state between runs."""
        self._recent_arrivals.clear()
        self._recent_energies.clear()

    def _estimate_load_hz(self, arrival_time_s: float) -> float:
        self._recent_arrivals.append(arrival_time_s)
        if len(self._recent_arrivals) < 2:
            return 0.0
        span = max(1e-6, self._recent_arrivals[-1] - self._recent_arrivals[0])
        return (len(self._recent_arrivals) - 1) / span

    def _estimate_energy_pressure(self) -> float:
        if not self._recent_energies:
            return 0.0
        window_energy = sum(self._recent_energies)
        return min(1.5, window_energy / self.config.energy_budget_mj_per_window)

    def select_mode(self, packet: Packet, recent_rate_hz: float, energy_pressure: float) -> CheckMode:
        cfg = self.config
        # Always preserve heavy inspection for elevated base risk packets
        if packet.base_risk >= cfg.risk_bypass_threshold:
            return "heavy"

        under_load = recent_rate_hz >= cfg.load_threshold_hz
        under_energy_pressure = energy_pressure >= cfg.energy_pressure_threshold

        if under_load or under_energy_pressure:
            return "light"
        return "heavy"

    def observe_energy(self, energy_mj: float) -> None:
        """Record packet energy to update sliding-window pressure."""
        self._recent_energies.append(energy_mj)


def run_scheduler_simulation(
    packets: list[Packet],
    node: EdgeSecurityNode,
    scheduler: SecurityScheduler,
    node_seed: int = 101,
) -> list[SimulationRecord]:
    """Run a deterministic paired simulation over ``packets``."""
    node.reset_rng(seed=node_seed)
    if isinstance(scheduler, AdaptiveThresholdScheduler):
        scheduler.reset()

    records: list[SimulationRecord] = []
    window_arrivals: deque[float] = deque(maxlen=32)
    window_energies: deque[float] = deque(maxlen=32)
    budget_mj = 540.0

    for pkt in packets:
        window_arrivals.append(pkt.arrival_time_s)
        if len(window_arrivals) >= 2:
            span = max(1e-6, window_arrivals[-1] - window_arrivals[0])
            rate_hz = (len(window_arrivals) - 1) / span
        else:
            rate_hz = 0.0

        pressure = min(1.5, sum(window_energies) / budget_mj) if window_energies else 0.0
        mode = scheduler.select_mode(pkt, recent_rate_hz=rate_hz, energy_pressure=pressure)

        result: InspectionResult = node.inspect(
            base_risk=pkt.base_risk,
            payload_bytes=pkt.payload_bytes,
            mode=mode,
            threat_family=pkt.threat_family,
        )
        window_energies.append(result.energy_mj)

        records.append(
            SimulationRecord(
                packet_id=pkt.packet_id,
                arrival_time_s=pkt.arrival_time_s,
                is_malicious=pkt.is_malicious,
                base_risk=pkt.base_risk,
                threat_family=pkt.threat_family,
                mode=result.mode,
                latency_ms=result.latency_ms,
                energy_mj=result.energy_mj,
                risk_score=result.risk_score,
                predicted_malicious=result.predicted_malicious,
            )
        )

    return records
