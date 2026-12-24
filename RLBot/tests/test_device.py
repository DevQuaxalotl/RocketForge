"""Verify device selection and early CUDA failure without connecting to a match."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

EXECUTABLE = Path(sys.argv[1]).resolve()
DEFAULT = sys.argv[2]

# Read from the header so the marker below stays the current format when the format moves on.
SAVE_FORMAT_HEADER = (Path(__file__).resolve().parents[2]
    / "ForgeTraining/Learner/Inference/src/public/RocketForgeInference/Core/SaveFormat.h")
RELEASE, DEV_REVISION = re.search(
    r"SAVE_FORMAT_VERSION = \{\.release = (\d+)(?:, \.devRevision = (\d+))?\};", SAVE_FORMAT_HEADER.read_text()).groups()
SAVE_FORMAT_MARKER = {"save_format": int(RELEASE), "dev_revision": int(DEV_REVISION or 0)}

class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rocketforge device ")
        self.addCleanup(self.temp.cleanup)
        self.env = os.environ.copy()
        self.env.pop("RLBOT_AGENT_ID", None)
        self.env["CUDA_VISIBLE_DEVICES"] = "-1"
        # Device selection and setup validation run before the actor weights are read.
        (Path(self.temp.name) / "POLICY.lt").touch()
        # A current-format marker lets the launch pass the save-format check and reach the setup it means to test.
        (Path(self.temp.name) / "save_format.json").write_text(json.dumps(SAVE_FORMAT_MARKER))
        self.missing_setup = str(Path(self.temp.name) / "missing.json")

    def launch(self, *args):
        result = subprocess.run([str(EXECUTABLE), *args, "--model-dir", self.temp.name, "--agent-setup", self.missing_setup],
            cwd=self.temp.name, env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_missing_value(self):
        result = subprocess.run([str(EXECUTABLE), "--device"], cwd=self.temp.name,
            env=self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1)
        self.assertIn("--device requires gpu or cpu", result.stderr)

    def test_invalid_value(self):
        self.assertIn("--device must be gpu or cpu", self.launch("--device", "auto"))

    def test_cpu_does_not_initialize_cuda(self):
        output = self.launch("--device", "cpu")
        self.assertNotIn("GPU initialization failed:", output)
        self.assertIn(f"Cannot read model setup: {self.missing_setup}", output)

    def test_gpu_failure_never_falls_back(self):
        output = self.launch("--device", "gpu")
        self.assertIn("RocketForge RLBot: GPU initialization failed:", output)
        self.assertNotIn(f"Cannot read model setup: {self.missing_setup}", output)

    def test_default_matches_build(self):
        output = self.launch()
        expected = "RocketForge RLBot: GPU initialization failed:" if DEFAULT == "gpu" else f"Cannot read model setup: {self.missing_setup}"
        self.assertIn(expected, output)

    def test_explicit_last_argument_wins(self):
        output = self.launch("--device", "gpu", "--device", "cpu")
        self.assertNotIn("GPU initialization failed:", output)
        self.assertIn(f"Cannot read model setup: {self.missing_setup}", output)

    def test_input_delay_takes_auto_or_ticks(self):
        for value in ("auto", "3"):
            self.assertIn(f"Cannot read model setup: {self.missing_setup}", self.launch("--device", "cpu", "--input-delay", value))

        rejected = "--input-delay must be auto or a number of ticks, 1 or more"

        for value in ("0", "-1", "3x"):
            self.assertIn(rejected, self.launch("--device", "cpu", "--input-delay", value))

        self.assertIn(rejected, self.run_bare("--device", "cpu", "--input-delay"))

    def run_bare(self, *args, env=None):
        result = subprocess.run([str(EXECUTABLE), *args], cwd=self.temp.name,
            env=env or self.env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_unknown_argument_is_rejected(self):
        self.assertIn("Unknown argument --modle-dir", self.run_bare("--device", "cpu", "--modle-dir", self.temp.name))

    def test_path_options_require_a_value(self):
        self.assertIn("--model-dir requires a path", self.run_bare("--model-dir"))
        self.assertIn("--agent-setup requires a path", self.run_bare("--agent-setup", "--device", "cpu"))

    def test_explicit_model_folder_without_a_model_never_falls_back(self):
        empty = Path(self.temp.name) / "empty"
        empty.mkdir()
        output = self.run_bare("--device", "cpu", "--model-dir", str(empty))
        self.assertIn(f'--model-dir "{empty}" holds no POLICY.lt', output)

        env = dict(self.env, ROCKETFORGE_MODEL_DIR=str(empty))
        self.assertIn(f'ROCKETFORGE_MODEL_DIR "{empty}" holds no POLICY.lt', self.run_bare("--device", "cpu", env=env))

if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
