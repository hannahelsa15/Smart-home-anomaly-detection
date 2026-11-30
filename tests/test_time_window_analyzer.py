import importlib.util
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODULE_PATH = Path("src/evaluation/time_window_analyzer.py")

spec = importlib.util.spec_from_file_location(
    "time_window_analyzer", MODULE_PATH
)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


class TestTimeWindowAnalyzer(unittest.TestCase):

    def test_ist_timestamp_conversion(self):
        naive = analyzer.parse_timestamp("2026-11-21T01:00:00")
        aware = datetime.fromisoformat(
            "2026-11-21T01:00:00+05:30"
        ).astimezone(timezone.utc)

        self.assertEqual(naive, aware)

    def test_five_second_window_grouping(self):
        rows = [
            {
                "timestamp": "2026-11-21T01:00:01",
                "src_ip": "192.168.29.63",
                "dst_port": "80",
                "protocol": "TCP"
            },
            {
                "timestamp": "2026-11-21T01:00:04",
                "src_ip": "192.168.29.63",
                "dst_port": "443",
                "protocol": "TCP"
            },
            {
                "timestamp": "2026-11-21T01:00:06",
                "src_ip": "192.168.29.18",
                "dst_port": "443",
                "protocol": "TCP"
            }
        ]

        windows, sources, summary = analyzer.analyze_rows(
            rows, window_seconds=5
        )

        self.assertEqual(summary["total_flows"], 3)
        self.assertEqual(summary["number_of_windows"], 2)
        self.assertEqual(windows[0]["flow_count"], 2)
        self.assertEqual(windows[1]["flow_count"], 1)

    def test_unique_sources_and_destination_ports(self):
        rows = [
            {
                "timestamp": "2026-11-21T01:00:01",
                "src_ip": "192.168.29.63",
                "dst_port": "80",
                "protocol": "TCP"
            },
            {
                "timestamp": "2026-11-21T01:00:04",
                "src_ip": "192.168.29.63",
                "dst_port": "443",
                "protocol": "TCP"
            },
            {
                "timestamp": "2026-11-21T01:00:06",
                "src_ip": "192.168.29.18",
                "dst_port": "443",
                "protocol": "TCP"
            }
        ]

        windows, sources, summary = analyzer.analyze_rows(rows, 5)

        self.assertEqual(windows[0]["unique_source_count"], 1)
        self.assertEqual(
            windows[0]["unique_destination_port_count"], 2
        )
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["flow_count"], 2)
        self.assertEqual(
            sources[0]["unique_destination_port_count"], 2
        )

    def test_empty_input(self):
        windows, sources, summary = analyzer.analyze_rows([])

        self.assertEqual(windows, [])
        self.assertEqual(sources, [])
        self.assertEqual(summary["total_flows"], 0)
        self.assertEqual(summary["number_of_windows"], 0)
        self.assertEqual(summary["average_flows_per_window"], 0)
        self.assertEqual(summary["maximum_flows_per_window"], 0)

    def test_invalid_window_size(self):
        with self.assertRaises(ValueError):
            analyzer.analyze_rows([], window_seconds=0)

        with self.assertRaises(ValueError):
            analyzer.analyze_rows([], window_seconds=-5)

    def test_missing_required_columns(self):
        rows = [{
            "timestamp": "2026-11-21T01:00:01",
            "src_ip": "192.168.29.63"
        }]

        with self.assertRaises(ValueError):
            analyzer.analyze_rows(rows)

    def test_invalid_timestamp(self):
        rows = [{
            "timestamp": "not-a-valid-timestamp",
            "src_ip": "192.168.29.63",
            "dst_port": "80",
            "protocol": "TCP"
        }]

        with self.assertRaises(ValueError):
            analyzer.analyze_rows(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
