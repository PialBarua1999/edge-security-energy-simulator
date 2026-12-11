"""Synthetic IoT traffic and risk-profile generator using a Poisson arrival process.

Designed for Python 3.15.2+ with deterministic seeding so that
``AlwaysHeavyScheduler`` and ``AdaptiveThresholdScheduler`` are evaluated
against identical synthetic packet streams and random draws.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True, slots=True)
class Packet:
    """Represents a single IoT packet arriving at an edge security node."""

    packet_id: int
    arrival_time_s: float
    inter_arrival_s: float
    payload_bytes: int
    base_risk: float
    is_malicious: bool
    threat_family: str


def generate_poisson_traffic(
    rate_lambda: float,
    num_packets: int = 2000,
    seed: int = 42,
    malicious_ratio: float = 0.15,
) -> list[Packet]:
    """Generate a deterministic sequence of IoT packets under a Poisson process.

    Args:
        rate_lambda: Mean packet arrival rate (packets per second, ``lambda > 0``).
        num_packets: Total number of packets to generate.
        seed: RNG seed for reproducible inter-arrival times and risk draws.
        malicious_ratio: Base fraction of packets belonging to malicious families.

    Returns:
        A list of :class:`Packet` instances ordered by arrival time.
    """
    if rate_lambda <= 0.0:
        msg = f"rate_lambda must be positive, got {rate_lambda}"
        raise ValueError(msg)
    if num_packets <= 0:
        msg = f"num_packets must be positive, got {num_packets}"
        raise ValueError(msg)

    rng = np.random.default_rng(seed)
    inter_arrivals = rng.exponential(scale=1.0 / rate_lambda, size=num_packets)
    arrival_times = np.cumsum(inter_arrivals)
    payload_sizes = rng.integers(low=64, high=1500, size=num_packets)

    is_malicious_draw = rng.random(size=num_packets) < malicious_ratio
    threat_families: list[str] = []
    base_risks = np.empty(num_packets, dtype=np.float64)

    for idx in range(num_packets):
        if is_malicious_draw[idx]:
            family_roll = rng.random()
            if family_roll < 0.45:
                # Subtle/low-and-slow threats (e.g., stealth DGA/beaconing)
                threat_families.append("subtle_dga_beacon")
                base_risks[idx] = float(np.clip(rng.beta(a=3.5, b=3.2), 0.18, 0.88))
            elif family_roll < 0.80:
                # Moderate anomaly / protocol drift
                threat_families.append("protocol_anomaly")
                base_risks[idx] = float(np.clip(rng.beta(a=5.5, b=2.0), 0.35, 0.96))
            else:
                # High-confidence exploit / flood signature
                threat_families.append("high_severity_exploit")
                base_risks[idx] = float(np.clip(rng.beta(a=8.5, b=1.3), 0.65, 0.995))
        else:
            threat_families.append("benign_telemetry")
            # Occasional benign burst/jitter creates realistic false-positive pressure
            base_risks[idx] = float(np.clip(rng.beta(a=1.6, b=7.5), 0.01, 0.62))

    packets = [
        Packet(
            packet_id=i,
            arrival_time_s=float(arrival_times[i]),
            inter_arrival_s=float(inter_arrivals[i]),
            payload_bytes=int(payload_sizes[i]),
            base_risk=float(base_risks[i]),
            is_malicious=bool(is_malicious_draw[i]),
            threat_family=threat_families[i],
        )
        for i in range(num_packets)
    ]
    return packets
