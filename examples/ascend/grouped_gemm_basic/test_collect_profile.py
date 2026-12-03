"""CPU-only collection tests; no profiler, Torch, simulator or NPU execution."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import collect_profile as collection

ROOT = Path(__file__).resolve().parent


def arguments(mode="device", plan=False):
    parser = argparse.ArgumentParser()
    collection.add_profile_arguments(parser)
    args = parser.parse_args(["--profile", mode] + (["--profile-plan-only"] if plan else []))
    args.cores, args.stages, args.l0_slots, args.seed, args.device = 28, 2, 2, 2026, 0
    args.task_order = "balanced"
    args.route_policy = "auto"
    return args


class CollectionChecks(unittest.TestCase):
    def test_linear_schedule_is_forwarded_to_profile_worker(self):
        args = arguments()
        args.task_order = "linear"
        command = collection.profile_command(args, "F04", Path("/out"), ROOT / "run.py")
        self.assertEqual(command[command.index("--task-order") + 1], "linear")

    def test_device_command_keeps_all_requested_metrics_and_target(self):
        command = collection.profile_command(arguments(), "F02", Path("/out with spaces"), ROOT / "run.py")
        self.assertEqual(command[:2], ["msprof", "op"])
        self.assertIn("--aic-metrics=Default,PipeTimeline,Occupancy,Roofline,Memory", command)
        self.assertIn("--kernel-name=main_kernel", command)
        self.assertIn("--output=/out with spaces/tool", command)
        self.assertNotIn("--bench", command)
        self.assertNotIn("simulator", command)

    def test_simulator_command_has_distinct_metrics_soc_and_dump(self):
        command = collection.profile_command(arguments("simulator"), "F01", Path("/out"), ROOT / "run.py")
        self.assertEqual(command[:3], ["msprof", "op", "simulator"])
        self.assertIn("--aic-metrics=PipeUtilization,ResourceConflictRatio", command)
        self.assertIn("--soc-version=Ascend950PR_9579", command)
        self.assertIn("--dump=true", command)
        self.assertFalse(any("PipeTimeline" in x for x in command))

    def test_old_help_is_rejected_without_silent_reduced_metrics(self):
        text = "--kernel-name --aic-metrics --launch-count --output --replay-mode --warm-up Default Roofline Memory"
        with self.assertRaisesRegex(RuntimeError, "PipeTimeline, Occupancy"):
            collection.check_capabilities(text, arguments())

    def test_plan_only_cli_needs_no_device_or_profiler(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "output with spaces"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "run.py"),
                    "--case",
                    "F02",
                    "--profile",
                    "device",
                    "--profile-plan-only",
                    "--output",
                    str(output),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            receipt = json.loads((output / "collection.json").read_text())
            self.assertEqual(receipt["status"], "planned_not_run")
            self.assertEqual(receipt["candidate_id"], "group3-v010-bf16")
            self.assertEqual(
                receipt["kernel_configuration"]["per_case"]["F02"],
                {
                    "route": "panel256-tail-v009",
                    "implementation_parent": "group3-v006",
                    "block_m": 128,
                    "block_n": 128,
                    "l0_k": 128,
                    "l1_m": 256,
                    "l1_n": 256,
                    "l1_k": 128,
                    "task_order": "balanced",
                    "l1_buffer_versions": 3,
                    "k_pipeline_stages": 3,
                },
            )
            self.assertEqual(len(receipt["cases"]), 1)
            self.assertFalse((output / "profiler-help.txt").exists())

    def test_profile_and_bench_cannot_mix(self):
        result = subprocess.run([sys.executable, str(ROOT / "run.py"), "--profile", "device", "--bench"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("separate runs", result.stderr)

    def _collect_fake(self, temporary, failed, wrong_route=False, wrong_schedule=False):
        output = Path(temporary) / "result"
        help_text = (
            "--kernel-name --aic-metrics --launch-count --output --replay-mode --warm-up Default PipeTimeline Occupancy Roofline Memory"
        )

        def fake_run(command, **kwargs):
            if "--help" in command:
                return subprocess.CompletedProcess(command, 0, help_text, "")
            if "--version" in command:
                return subprocess.CompletedProcess(command, 0, "test fixture", "")
            folder = output / "profiles/device/F02"
            (folder / "tool").mkdir()
            (folder / "tool/trace.json").write_text('{"traceEvents": []}')
            if not failed:
                (folder / "validation").mkdir()
                hashes = {
                    name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                    for name in ("grouped_gemm.py", "run.py", "tile_plan.py", "check_l0b.py", "collect_profile.py", "benchmark_metrics.py")
                }
                receipt = {
                    "status": "completed",
                    "source_sha256": hashes,
                    "configuration_id": "group3-v010-bf16-policyauto-balanced-l0slots2-stages2-cores28",
                    "kernel_configuration": {"route_policy": "auto", "per_case": {"F02": collection.kernel_configuration((64, 128, 256))}},
                    "cases": [
                        {
                            "case": "F02",
                            "sizes": [64, 128, 256],
                            "K": 8192,
                            "N": 8192,
                            "accuracy": "passed",
                            "dtype": "bfloat16",
                            "kernel_configuration": collection.kernel_configuration((64, 128, 256)),
                            "panel_schedule": collection.kernel_schedule((64, 128, 256)),
                        }
                    ],
                }
                if wrong_route:
                    receipt["cases"][0]["kernel_configuration"]["l1_n"] = 128
                if wrong_schedule:
                    receipt["cases"][0]["panel_schedule"]["total_tasks"] = 96
                (folder / "validation/result.json").write_text(json.dumps(receipt))
            return subprocess.CompletedProcess(command, 7 if failed else 0)

        with (
            mock.patch.object(collection.shutil, "which", return_value="/test/msprof"),
            mock.patch.object(collection.subprocess, "run", side_effect=fake_run),
        ):
            code = collection.collect_profiles(
                arguments(), {"F02": {"sizes": (64, 128, 256), "K": 8192, "N": 8192}}, output, ROOT / "run.py", "group3-v010-bf16"
            )
        return code, json.loads((output / "collection.json").read_text())

    def test_failed_tool_preserves_partial_raw_data_and_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, receipt = self._collect_fake(temporary, True)
            self.assertEqual(code, 1)
            self.assertEqual(receipt["status"], "failed")
            self.assertEqual(receipt["cases"][0]["exit_code"], 7)
            self.assertEqual(len(receipt["cases"][0]["raw_files"]), 1)

    def test_saved_files_are_not_claimed_as_verified_metric_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, receipt = self._collect_fake(temporary, False)
            self.assertEqual(code, 0)
            self.assertEqual(receipt["status"], "files_saved_pending_review")

    def test_worker_schedule_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, receipt = self._collect_fake(temporary, False, wrong_schedule=True)
            self.assertEqual(code, 1)
            self.assertIn("task schedule", receipt["traceback"])

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as temporary, self.assertRaises(FileExistsError):
            collection.collect_profiles(
                arguments(plan=True), {"F01": {"sizes": (64,), "K": 8192, "N": 8192}}, Path(temporary), ROOT / "run.py", "group3-v010-bf16"
            )

    def test_worker_route_mismatch_is_rejected_even_with_matching_run_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            code, receipt = self._collect_fake(temporary, False, wrong_route=True)
            self.assertEqual(code, 1)
            self.assertIn("shape route does not match", receipt["traceback"])

    def test_all_case_plan_records_actual_tiles_and_forced_route_is_forwarded(self):
        with tempfile.TemporaryDirectory() as temporary:
            for policy in ("auto", "v008", "v007", "panel256"):
                folder = Path(temporary) / policy
                done = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "run.py"),
                        "--profile",
                        "device",
                        "--profile-plan-only",
                        "--route-policy",
                        policy,
                        "--output",
                        str(folder),
                    ],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(done.returncode, 0, done.stderr)
                report = json.loads((folder / "collection.json").read_text())
                cfg = report["kernel_configuration"]["per_case"]
                self.assertEqual(cfg["F01"]["l1_n"], 128 if policy != "panel256" else 256)
                self.assertEqual(cfg["F03"]["l1_k"], 256 if policy != "panel256" else 128)
                self.assertEqual(cfg["F04"]["l1_n"], 256)
                self.assertEqual(cfg["F06"]["route"], "n4-cube-ub")
                f02 = next(x for x in report["cases"] if x["case"] == "F02")
                self.assertEqual(f02["task_schedule"]["total_tasks"], 108 if policy in ("auto", "v008") else 96)
                f06 = next(x for x in report["cases"] if x["case"] == "F06")
                self.assertEqual((f06["sizes"], f06["K"], f06["N"]), ([256, 256], 256, 4))
                f07 = next(x for x in report["cases"] if x["case"] == "F07")
                self.assertEqual((f07["sizes"], f07["K"], f07["N"]), ([128] * 32, 7168, 4096))
                self.assertEqual(f07["task_schedule"]["total_tasks"], 512)
                self.assertEqual(cfg["F07"]["route"], "uniform128-f07")
                for record in report["cases"]:
                    self.assertEqual(record["kernel_configuration"], cfg[record["case"]])
                    self.assertEqual(record["argv"][record["argv"].index("--route-policy") + 1], policy)
                self.assertFalse((folder / "profiler-help.txt").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
