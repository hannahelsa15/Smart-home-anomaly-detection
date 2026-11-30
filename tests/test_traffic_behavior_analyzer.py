import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = Path("src/evaluation/traffic_behavior_analyzer.py")

spec = importlib.util.spec_from_file_location(
    "traffic_behavior_analyzer", MODULE_PATH
)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


class TestTrafficBehaviorAnalyzer(unittest.TestCase):

    def setUp(self):
        self.windows = [
            {
                "window_start_utc": f"2026-11-21T00:00:{second:02d}+00:00",
                "flow_count": flows,
                "unique_source_count": 1,
                "unique_destination_port_count": ports
            }
            for second, flows, ports in [
                (0, 1, 1),
                (5, 2, 3),
                (10, 3, 2),
                (15, 4, 2)
            ]
        ]

        self.sources = [
            {
                "window_start_utc": self.windows[0]["window_start_utc"],
                "src_ip": "192.168.29.63",
                "flow_count": 3,
                "unique_destination_port_count": 2
            },
            {
                "window_start_utc": self.windows[1]["window_start_utc"],
                "src_ip": "192.168.29.63",
                "flow_count": 2,
                "unique_destination_port_count": 2
            },
            {
                "window_start_utc": self.windows[2]["window_start_utc"],
                "src_ip": "192.168.29.18",
                "flow_count": 4,
                "unique_destination_port_count": 3
            }
        ]

    def test_percentile_calculation(self):
        self.assertEqual(
            analyzer.percentile([1, 2, 3, 4], 75), 3
        )

    def test_busy_window_detection(self):
        busy, _, _, _, summary = analyzer.analyze_behavior(
            self.windows, self.sources, 75
        )

        self.assertEqual(summary["busy_window_reference_threshold"], 3)
        self.assertEqual(len(busy), 2)
        self.assertEqual(
            [row["flow_count"] for row in busy], [3, 4]
        )

    def test_source_activity_ranking(self):
        _, ranked, _, _, summary = analyzer.analyze_behavior(
            self.windows, self.sources, 75
        )

        self.assertEqual(summary["unique_source_ips"], 2)
        self.assertEqual(ranked[0]["src_ip"], "192.168.29.63")
        self.assertEqual(ranked[0]["total_flows"], 5)
        self.assertEqual(ranked[0]["active_windows"], 2)

    def test_port_diversity_changes(self):
        _, _, changes, significant, _ = analyzer.analyze_behavior(
            self.windows, self.sources, 50
        )

        self.assertEqual(len(changes), 3)
        self.assertEqual(changes[0]["change_in_unique_ports"], 2)
        self.assertEqual(changes[1]["change_in_unique_ports"], -1)
        self.assertEqual(changes[2]["change_in_unique_ports"], 0)
        self.assertEqual(len(significant), 2)

    def test_empty_input(self):
        busy, ranked, changes, significant, summary = (
            analyzer.analyze_behavior([], [], 95)
        )

        self.assertEqual(busy, [])
        self.assertEqual(ranked, [])
        self.assertEqual(changes, [])
        self.assertEqual(significant, [])
        self.assertEqual(summary["total_windows_analyzed"], 0)

    def test_invalid_percentile(self):
        with self.assertRaises(ValueError):
            analyzer.analyze_behavior(
                self.windows, self.sources, 0
            )

        with self.assertRaises(ValueError):
            analyzer.analyze_behavior(
                self.windows, self.sources, 101
            )

    def test_invalid_percentile_helper(self):
        with self.assertRaises(ValueError):
            analyzer.percentile([1, 2, 3], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
