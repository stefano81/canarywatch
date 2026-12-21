"""The .env file must be honoured by every entry point, including direct
``uv run canary-*`` invocations that never touch scripts/env.sh.

paths.py captures the OUTLIERS_* variables at import time, so it loads
.env itself; these tests run fresh interpreters to exercise exactly that
import path.
"""

import os
import subprocess
import sys

PROBE = "from canarywatch.paths import CACHE_PATH; print(CACHE_PATH)"


def test_env_file_is_read_at_import(tmp_path):
    (tmp_path / ".env").write_text("OUTLIERS_CACHE_PATH=/tmp/from_dotenv\n")
    result = subprocess.run([sys.executable, "-c", PROBE], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "/tmp/from_dotenv"


def test_real_environment_takes_precedence_over_env_file(tmp_path):
    (tmp_path / ".env").write_text("OUTLIERS_CACHE_PATH=/tmp/from_dotenv\n")
    env = {**os.environ, "OUTLIERS_CACHE_PATH": "/tmp/from_shell"}
    result = subprocess.run([sys.executable, "-c", PROBE], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.stdout.strip() == "/tmp/from_shell"


def test_default_when_no_env_file(tmp_path):
    result = subprocess.run([sys.executable, "-c", PROBE], cwd=tmp_path, capture_output=True, text=True)
    assert result.stdout.strip() == "./cache"


def test_hf_token_from_env_file_is_visible_to_entry_module(tmp_path):
    # HF_TOKEN from .env must be in os.environ once any canarywatch entry
    # module is imported (huggingface_hub reads it at request time).
    (tmp_path / ".env").write_text("HF_TOKEN=hf_test_token_value\n")
    probe = "import canarywatch.experiments.run, os; print('HF_TOKEN' in os.environ)"
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "True" in result.stdout
