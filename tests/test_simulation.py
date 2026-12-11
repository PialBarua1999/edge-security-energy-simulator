import unittest
from src.edge_node import EdgeNodeConfig, EdgeSecurityNode
from src.scheduler import AdaptiveThresholdScheduler, AlwaysHeavyScheduler, run_scheduler_simulation
from src.traffic_gen import generate_poisson_traffic

class TestEdgeSimulation(unittest.TestCase):
    def test_reproducibility(self):
        pkts = generate_poisson_traffic(rate_lambda=60.0, num_packets=400, seed=2026)
        r1 = run_scheduler_simulation(pkts, EdgeSecurityNode(EdgeNodeConfig(), 101), AdaptiveThresholdScheduler(), 101)
        r2 = run_scheduler_simulation(pkts, EdgeSecurityNode(EdgeNodeConfig(), 101), AdaptiveThresholdScheduler(), 101)
        self.assertEqual([(x.mode, round(x.latency_ms, 6), round(x.energy_mj, 6)) for x in r1],
                         [(x.mode, round(x.latency_ms, 6), round(x.energy_mj, 6)) for x in r2])

    def test_latency_and_energy_bounds(self):
        pkts = generate_poisson_traffic(rate_lambda=80.0, num_packets=600, seed=2026)
        node = EdgeSecurityNode(EdgeNodeConfig(), 101)
        heavy = run_scheduler_simulation(pkts, node, AlwaysHeavyScheduler(), 101)
        light = [node.inspect(p.base_risk, p.payload_bytes, "light", p.threat_family) for p in pkts[:200]]
        self.assertLess(sum(x.latency_ms for x in light)/len(light), sum(x.latency_ms for x in heavy)/len(heavy))
        self.assertLess(sum(x.energy_mj for x in light)/len(light), sum(x.energy_mj for x in heavy)/len(heavy))

if __name__ == "__main__":
    unittest.main()
