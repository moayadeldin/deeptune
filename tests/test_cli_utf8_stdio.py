"""deeptune.py must not crash on its emoji report titles when stdout is not UTF-8.

Regression: a finished V-JEPA 2 run (output redirected to a file on Windows, so
cp1252) died in print_training_log_table with UnicodeEncodeError after saving
its results. The CLI entry now reconfigures stdio to UTF-8.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EMOJI = "\U0001f4cd"

SNIPPET = (
    "import sys; sys.path.insert(0, {root!r});"
    "import deeptune; {call}"
    "print(' ' + {emoji!r} + ' report')"
)


def _run(call):
    env = dict(os.environ, PYTHONIOENCODING="cp1252", CUDA_VISIBLE_DEVICES="-1")
    code = SNIPPET.format(root=str(ROOT), call=call, emoji=EMOJI)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                          capture_output=True, timeout=300)


def test_cp1252_stdout_fails_without_the_guard():
    # Shows the test environment really reproduces the bug.
    r = _run("")
    assert r.returncode != 0
    assert b"UnicodeEncodeError" in r.stderr


def test_ensure_utf8_stdio_lets_emoji_through():
    r = _run("deeptune.ensure_utf8_stdio();")
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")[-2000:]
    assert (EMOJI + " report").encode("utf-8") in r.stdout


def test_main_entry_calls_the_guard():
    src = (ROOT / "deeptune.py").read_text(encoding="utf-8")
    entry = src[src.index('if __name__ == "__main__":'):]
    assert entry.index("ensure_utf8_stdio()") < entry.index("main()")
