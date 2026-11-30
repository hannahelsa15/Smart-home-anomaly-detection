import csv
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess

MODULE_PATH = Path("src/evaluation/run_evaluation_pipeline.py")

spec = importlib.util.spec_from_file_location(
    "evaluation_runner", MODULE_PATH
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EvaluationRunnerTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.old_cwd = Path.cwd()
        os.chdir(self.temp.name)
        self.addCleanup(os.chdir, self.old_cwd)

        self.required = Path("required_input.csv")
        self.validator = Path("validator.py")
        self.ssh_summary = Path("ssh_summary.json")
        self.ssh_flows = Path("ssh_flows.csv")

        self.required.write_text("test data", encoding="utf-8")
        self.validator.write_text("# test", encoding="utf-8")

        self.ssh_flows.write_text(
            "ssh_classification,original_prediction\n"
            "AUTHORIZED_SSH_CANDIDATE,ANOMALY\n",
            encoding="utf-8",
        )

        summary = {
            "total_flows": 1,
            "classification_counts": {
                "AUTHORIZED_SSH_CANDIDATE": 1
            },
            "ssh_flow_count": 1,
            "ssh_anomaly_count": 1,
            "trusted_peer_flow_count": 1,
            "trusted_peer_anomaly_count": 1,
            "missing_predictions": 0,
            "duplicate_flow_keys": 0,
            "duplicate_prediction_keys": 0,
        }

        self.ssh_summary.write_text(
            json.dumps(summary), encoding="utf-8"
        )

        self.files_patch = patch.object(
            runner, "REQUIRED_FILES", [self.required]
        )
        self.validator_patch = patch.object(
            runner, "VALIDATOR", self.validator
        )
        self.ssh_summary_patch = patch.object(
            runner, "SSH_SUMMARY", self.ssh_summary
        )
        self.ssh_flows_patch = patch.object(
            runner, "SSH_FLOWS", self.ssh_flows
        )

        for p in (
            self.files_patch,
            self.validator_patch,
            self.ssh_summary_patch,
            self.ssh_flows_patch,
        ):
            p.start()
            self.addCleanup(p.stop)

    def test_successful_validation(self):
        result = subprocess.CompletedProcess(
            args=["validator"], returncode=0,
            stdout="ALL CHECKS PASSED", stderr=""
        )

        with patch.object(
            runner.subprocess, "run", return_value=result
        ) as run:
            runner.main()

        run.assert_called_once()
        logs = list(Path("evaluation_pipeline_runs").glob("*.txt"))
        self.assertEqual(len(logs), 1)
        content = logs[0].read_text(encoding="utf-8")
        self.assertIn("SSH-AWARE VALIDATION: PASS", content)
        self.assertIn("FINAL RESULT: PASS", content)

    def test_missing_input_stops_before_validator(self):
        self.required.unlink()

        with patch.object(runner.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                runner.main()

        run.assert_not_called()
        logs = list(Path("evaluation_pipeline_runs").glob("*.txt"))
        self.assertEqual(len(logs), 1)
        content = logs[0].read_text(encoding="utf-8")
        self.assertIn("PIPELINE STOPPED", content)
        self.assertIn("FINAL RESULT: FAIL", content)

    def test_validator_failure_is_recorded(self):
        result = subprocess.CompletedProcess(
            args=["validator"], returncode=1,
            stdout="VALIDATION FAILED", stderr="test error"
        )

        with patch.object(
            runner.subprocess, "run", return_value=result
        ):
            with self.assertRaises(SystemExit):
                runner.main()

        logs = list(Path("evaluation_pipeline_runs").glob("*.txt"))
        self.assertEqual(len(logs), 1)
        content = logs[0].read_text(encoding="utf-8")
        self.assertIn("CONSOLIDATED VALIDATION: FAIL", content)
        self.assertIn("FINAL RESULT: FAIL", content)

    def test_ssh_summary_mismatch_stops_before_validator(self):
        summary = json.loads(self.ssh_summary.read_text())
        summary["ssh_anomaly_count"] = 0
        self.ssh_summary.write_text(json.dumps(summary))

        with patch.object(runner.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                runner.main()

        run.assert_not_called()
        logs = list(Path("evaluation_pipeline_runs").glob("*.txt"))
        content = logs[0].read_text(encoding="utf-8")
        self.assertIn("SSH-AWARE VALIDATION: FAIL", content)
        self.assertIn("SSH anomaly count mismatch", content)
        self.assertIn("FINAL RESULT: FAIL", content)

    def test_ssh_duplicate_count_stops_before_validator(self):
        summary = json.loads(self.ssh_summary.read_text())
        summary["duplicate_flow_keys"] = 1
        self.ssh_summary.write_text(json.dumps(summary))

        with patch.object(runner.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                runner.main()

        run.assert_not_called()
        logs = list(Path("evaluation_pipeline_runs").glob("*.txt"))
        content = logs[0].read_text(encoding="utf-8")
        self.assertIn("duplicate flow keys", content)

    def test_missing_ssh_output_stops_before_validator(self):
        self.ssh_flows.unlink()

        with patch.object(runner.subprocess, "run") as run:
            with self.assertRaises(SystemExit):
                runner.main()

        run.assert_not_called()
        logs = list(Path("evaluation_pipeline_runs").glob("*.txt"))
        content = logs[0].read_text(encoding="utf-8")
        self.assertIn("PIPELINE STOPPED", content)
        self.assertIn("FINAL RESULT: FAIL", content)


if __name__ == "__main__":
    unittest.main()
