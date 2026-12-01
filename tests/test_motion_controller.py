"""Compile the firmware's pure control logic without needing an ESP32 or Arduino."""
from pathlib import Path
import shutil
import subprocess

import pytest


def testMotionController(tmp_path):
	compiler = shutil.which("g++")
	if compiler is None:
		pytest.skip("g++ is needed for native firmware regression checks")
	root = Path(__file__).resolve().parents[1]
	executable = tmp_path / "motion_controller_test"
	build = subprocess.run(
		[compiler, "-std=c++11", "-Wall", "-Wextra", "-Werror", "-pedantic",
		 str(root / "tests" / "motion_controller_test.cpp"), "-o", str(executable)],
		capture_output=True, text=True, timeout=30,
	)
	assert build.returncode == 0, build.stdout + build.stderr
	result = subprocess.run([str(executable)], capture_output=True, text=True, timeout=10)
	assert result.returncode == 0, result.stdout + result.stderr
	assert "motion controller checks passed" in result.stdout
