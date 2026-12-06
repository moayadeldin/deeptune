"""Run deeptune.py off the render thread, with cancellation support.

Adapted from the same pattern used by the sibling df-analyze project's
desktop app (desktop/runner.py there): a background thread owns the
subprocess, streams its stdout into a queue the GUI polls from the render
loop, and cancellation kills the whole process tree so training/eval/embed
subprocesses (and their DataLoader workers) don't linger.
"""
from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import traceback
import codecs
from datetime import datetime, timezone
from uuid import uuid4
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

from . import analyse
from . import cli_options as co
from . import config as gc
from . import tools

DoneResult = Tuple[str, str]
DEEPTUNE_SCRIPT = Path(__file__).resolve().parents[1] / "deeptune.py"
INFER_SCRIPT = Path(__file__).resolve().parents[1] / "infer.py"
TRACK_SCRIPT = Path(__file__).resolve().parents[1] / "track.py"
SEGMENT_SCRIPT = Path(__file__).resolve().parents[1] / "segment.py"
ASK_SCRIPT = Path(__file__).resolve().parents[1] / "ask.py"
CHAPTERS_SCRIPT = Path(__file__).resolve().parents[1] / "chapters.py"  # E1: the Analyse page's Chapters card
ROOT = Path(__file__).resolve().parents[1]

# The device every run started from the GUI uses (G1; the sidebar's Device choice). deeptune.py and the other scripts
# take CUDA whenever torch sees it, so 'cpu' hides the GPUs from the run (CUDA_VISIBLE_DEVICES=-1) and 'cuda:N' shows
# only GPU N. 'auto' leaves the environment alone.
_device = 'auto'


def set_device(device: str) -> None:
    global _device
    co.device_env(device)  # raises on an unknown device
    _device = device or 'auto'


def device() -> str:
    return _device


def _apply_device(env: dict) -> dict:
    env.update(co.device_env(_device))
    return env


def device_record(env: dict) -> dict:
    """What a run record says about its device: the choice, and the CUDA_VISIBLE_DEVICES the run really got."""
    return {'device': _device, 'CUDA_VISIBLE_DEVICES': env.get('CUDA_VISIBLE_DEVICES')}


def device_line(env: dict) -> str:
    """The first line of every log. torch quietly falls back to the CPU when CUDA_VISIBLE_DEVICES names no GPU, so a
    cuda:N choice says how to check that it took effect."""
    value = env.get('CUDA_VISIBLE_DEVICES')
    line = f'Device: {_device} (CUDA_VISIBLE_DEVICES={"unset" if value is None else value}).'
    if _device.startswith('cuda:'):
        line += (f' If this machine has no GPU {_device[5:]}, torch sees no GPU and the run falls back to the CPU without an '
                 'error: check the device the run reports below.')
    return line + '\n'


def _terminate_process(process: subprocess.Popen[str]) -> None:
    """Stop the run and any worker processes (e.g. DataLoader workers) it started."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                timeout=10,
                check=False,
            )
        else:
            os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        if process.poll() is None:
            try:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
            except OSError:
                pass


@dataclass
class _ProcessState:
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    process: Optional[subprocess.Popen[str]] = None
    stopping: bool = False

    def stop_if_requested(self) -> None:
        with self.lock:
            process = self.process
            if (
                not self.cancel_requested.is_set()
                or self.stopping
                or process is None
                or process.poll() is not None
            ):
                return
            self.stopping = True
        threading.Thread(
            target=_terminate_process,
            args=(process,),
            daemon=True,
            name="deeptune-cancel",
        ).start()


@dataclass
class RunHandle:
    thread: threading.Thread
    log_queue: "queue.Queue[str]"
    done_queue: "queue.Queue[DoneResult]"
    _process_state: Optional[_ProcessState] = field(default=None, repr=False)
    session_dir: Optional[Path] = None

    @property
    def can_cancel(self) -> bool:
        state = self._process_state
        return (
            state is not None
            and self.thread.is_alive()
            and not state.cancel_requested.is_set()
        )

    def cancel(self) -> bool:
        """Request cancellation without blocking the GUI; false if unavailable."""
        state = self._process_state
        if state is None or not self.can_cancel:
            return False
        state.cancel_requested.set()
        try:
            self.log_queue.put_nowait("\nCancelling the run and its worker processes...\n")
        except queue.Full:
            pass
        state.stop_if_requested()
        return True

    def close(self, timeout: float = 15) -> None:
        """Keep the process owner alive until cancellation has reached its child."""
        self.cancel()
        self.thread.join(timeout=timeout)
        state = self._process_state
        if self.thread.is_alive() and state is not None and state.process is not None:
            _terminate_process(state.process)


def _worker_command(script: Path, worker_sentinel: str, args: list[str], module: str = '',
                    cwd: Optional[Path] = None) -> Tuple[list[str], Path]:
    """Builds the subprocess command + working directory for running
    `script` (deeptune.py, infer.py or track.py) with `args`, in either a normal
    checkout (a real python.exe handed the script's on-disk path) or a
    packaged build (see packaging/): there, sys.executable is this same
    combined GUI+worker executable rather than a standalone python.exe, so
    there's no on-disk script to hand it -- `worker_sentinel`
    ("--deeptune-worker" / "--infer-worker" / "--track-worker") tells desktop/app.py's own
    entry point (see the top of that file) which one to run in-process
    instead, and the executable's own install directory is used as cwd
    rather than the (source-checkout-only) script's parent.

    In a checkout, `module` runs `python -m module` instead (the evaluators set up no import path of their own), and
    `cwd` replaces the script's folder as the working directory (G2's tools all run from the repository root).
    """
    if getattr(sys, "frozen", False):
        return [sys.executable, worker_sentinel, *args], Path(sys.executable).resolve().parent
    if module:
        return [sys.executable, "-u", "-m", module, *args], cwd or ROOT
    return [sys.executable, "-u", str(script), *args], cwd or script.parent


def start_run(cfg: gc.RunConfig) -> RunHandle:
    """Launch deeptune.py for `cfg` and return progress queues the GUI polls."""
    cfg = gc.resolved_config(cfg)
    issues = gc.validate_run(cfg)
    if issues:
        raise ValueError('\n'.join(issues))
    session_dir = cfg.out / 'desktop-sessions' / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
    gc.save_config(cfg, session_dir / 'settings.json')
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = gc.build_argv(cfg)
    state = _ProcessState()
    thread = threading.Thread(
        target=_run_process,
        args=(args, log_q, done_q, state, session_dir),
        daemon=True,
        name="deeptune-run",
    )
    handle = RunHandle(thread, log_q, done_q, state, session_dir)
    thread.start()
    return handle


def _run_process(
    args: list[str],
    log_q: "queue.Queue[str]",
    done_q: "queue.Queue[DoneResult]",
    state: _ProcessState,
    session_dir: Optional[Path] = None,
) -> None:
    process: Optional[subprocess.Popen[str]] = None
    log_file = None
    out_dir = Path(args[args.index('--out') + 1])
    existing_runs = set(gc.list_runs(out_dir))
    result: DoneResult = ('error', 'Run did not finish.')
    started = datetime.now(timezone.utc).isoformat()
    devices: dict = {'device': _device}

    def emit(chunk: str) -> None:
        if log_file is not None:
            log_file.write(chunk)
            log_file.flush()
        try:
            log_q.put_nowait(chunk)
        except queue.Full:
            try:
                log_q.get_nowait()
            except queue.Empty:
                pass
            log_q.put_nowait(chunk)

    try:
        if session_dir is not None:
            log_file = (session_dir / 'run.log').open('w', encoding='utf-8')
            gc.write_json(session_dir / 'run.json', {'status': 'running', 'started': started, 'argv': args})
        if state.cancel_requested.is_set():
            result = ('cancelled', 'Run cancelled.')
            return
        env = os.environ.copy()
        # DeepTune's own print statements use emoji (e.g. print_training_log_table's
        # title); on a default Windows console codepage that raises a
        # UnicodeEncodeError that would otherwise look like the run itself failed,
        # even after training/eval/embed all completed successfully.
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        # Training has no interactive stdin; report authentication requirements
        # in the log instead of starting TabPFN's browser/login prompt.
        env.setdefault("TABPFN_NO_BROWSER", "1")
        # Avoid multiplying BLAS threads across every DataLoader worker.
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        _apply_device(env)
        devices.update(device_record(env))
        emit(device_line(env))
        emit("Starting DeepTune. The first import (torch/transformers) can take a moment...\n")
        cmd, run_cwd = _worker_command(DEEPTUNE_SCRIPT, "--deeptune-worker", args)
        process = subprocess.Popen(
            cmd,
            cwd=run_cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=-1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        with state.lock:
            state.process = process
        state.stop_if_requested()
        if process.stdout is not None:
            with process.stdout:
                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                while chunk := process.stdout.read1(4096):
                    emit(decoder.decode(chunk))
                emit(decoder.decode(b'', final=True))
        code = process.wait()
        if state.cancel_requested.is_set():
            result = ('cancelled', 'Run cancelled.')
        elif code == 0:
            result = ('success', '')
        else:
            result = ('error', f'DeepTune exited with code {code}. See the run log for details.')
    except BaseException as exc:
        if process is not None and process.poll() is None:
            _terminate_process(process)
        if state.cancel_requested.is_set():
            result = ('cancelled', 'Run cancelled.')
        else:
            result = ('error', f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}')
    finally:
        if log_file is not None:
            log_file.close()
            log_file = None
        if session_dir is not None:
            try:
                manifest = {'status': result[0], 'message': result[1], 'started': started,
                            'finished': datetime.now(timezone.utc).isoformat(), 'session_dir': str(session_dir), 'argv': args,
                            **devices}
                gc.write_json(session_dir / 'run.json', manifest)
                new_runs = set(gc.list_runs(out_dir)) - existing_runs
                if len(new_runs) == 1:
                    gc.write_json(next(iter(new_runs)) / 'desktop-run.json', manifest)
            except OSError as exc:
                emit(f'Could not save run status: {exc}\n')
        done_q.put(result)


def start_infer_run(cfg: gc.InferenceConfig) -> RunHandle:
    """Launch infer.py for `cfg` (the Test page's counterpart to
    start_run/deeptune.py) and return progress queues the GUI polls."""
    issues = gc.validate_infer_config(cfg)
    if issues:
        raise ValueError('\n'.join(issues))
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = gc.build_infer_argv(cfg)
    gc.write_overrides(cfg, args)  # overrides.json, when the test replaced what the run recorded
    model = gc.model_overrides(cfg)
    if model:
        log_q.put_nowait(f'WARNING: {gc.MODEL_OVERRIDE_WARNING} Overridden: {", ".join(sorted(model))}. '
                         f'See overrides.json.\n')
    state = _ProcessState()
    thread = threading.Thread(
        target=_infer_process,
        args=(args, log_q, done_q, state, Path(cfg.out)),
        daemon=True,
        name="deeptune-infer",
    )
    handle = RunHandle(thread, log_q, done_q, state, None)
    thread.start()
    return handle


def start_track_run(cfg: analyse.TrackConfig) -> RunHandle:
    """Launch track.py for `cfg` (the Analyse Video page's detector action)
    and return progress queues the GUI polls."""
    issues = analyse.validate_track_config(cfg)
    if issues:
        raise ValueError('\n'.join(issues))
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = analyse.build_track_argv(cfg)
    state = _ProcessState()
    thread = threading.Thread(
        target=_worker_process,
        args=(TRACK_SCRIPT, "--track-worker", "Tracking", analyse.loading_message(cfg.detector),
              args, log_q, done_q, state, '', Path(cfg.out)),
        daemon=True,
        name="deeptune-track",
    )
    handle = RunHandle(thread, log_q, done_q, state, None)
    thread.start()
    return handle


def start_segment_run(cfg: analyse.SegmentConfig) -> RunHandle:
    """Launch segment.py for `cfg` (the Analyse Video page's Segment card) and return progress queues the GUI polls."""
    issues = analyse.validate_segment_config(cfg)
    if issues:
        raise ValueError('\n'.join(issues))
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = analyse.build_segment_argv(cfg)
    state = _ProcessState()
    thread = threading.Thread(
        target=_worker_process,
        args=(SEGMENT_SCRIPT, "--segment-worker", "Segmentation",
              analyse.segment_loading_message(cfg.detector, bool(cfg.prompts)),
              args, log_q, done_q, state, '', Path(cfg.out)),
        daemon=True,
        name="deeptune-segment",
    )
    handle = RunHandle(thread, log_q, done_q, state, None)
    thread.start()
    return handle


def start_ask_run(cfg: analyse.AskConfig) -> RunHandle:
    """Launch ask.py for `cfg` (the Analyse Video page's Ask card) and return progress queues the GUI polls."""
    issues = analyse.validate_ask_config(cfg)
    if issues:
        raise ValueError('\n'.join(issues))
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = analyse.build_ask_argv(cfg)
    state = _ProcessState()
    thread = threading.Thread(
        target=_worker_process,
        args=(ASK_SCRIPT, "--ask-worker", "Ask", analyse.ask_loading_message(cfg.model),
              args, log_q, done_q, state, '', Path(cfg.out)),
        daemon=True,
        name="deeptune-ask",
    )
    handle = RunHandle(thread, log_q, done_q, state, None)
    thread.start()
    return handle


def start_chapters_run(cfg: analyse.ChapterConfig) -> RunHandle:
    """Launch chapters.py for `cfg` (the Analyse Video page's Chapters card)."""
    issues = analyse.validate_chapter_config(cfg)
    if issues:
        raise ValueError('\n'.join(issues))
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = analyse.build_chapter_argv(cfg)
    state = _ProcessState()
    thread = threading.Thread(
        target=_worker_process,
        args=(CHAPTERS_SCRIPT, "--chapters-worker", "Chapters", "Finding scene changes...", args, log_q, done_q, state,
              '', Path(cfg.out)),
        daemon=True,
        name="deeptune-chapters",
    )
    handle = RunHandle(thread, log_q, done_q, state, None)
    thread.start()
    return handle


def start_tool_run(cfg: tools.ToolConfig, extra: Optional[list] = None, leading: Optional[list] = None) -> RunHandle:
    """Launch a desktop/tools.TOOLS entry point for `cfg` (G1's pages, G2's Evaluate & Benchmarks page) and return
    progress queues the GUI polls. `extra` adds flags a button sets, such as --dry_run; `leading` puts words first,
    such as report.py's compare."""
    spec = cfg.spec
    if spec.checkout_only and getattr(sys, "frozen", False):
        raise ValueError(f'{spec.title} runs only from a source checkout: {spec.script} is not part of the packaged app.')
    issues = tools.validate_tool(cfg, leading)
    if issues:
        raise ValueError('\n'.join(issues))
    out = tools.output_folder(cfg, leading)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    log_q: "queue.Queue[str]" = queue.Queue(maxsize=2000)
    done_q: "queue.Queue[DoneResult]" = queue.Queue()
    args = tool_argv(cfg, extra, leading)
    state = _ProcessState()
    thread = threading.Thread(
        target=_worker_process,
        args=(ROOT / spec.script, "--tool-worker", spec.title,
              f"Starting {spec.module or spec.script}. The first import (torch/transformers) can take a moment...\n",
              args, log_q, done_q, state, spec.module or cfg.tool, tools.run_record_path(cfg, out), spec.module, ROOT),
        daemon=True,
        name=f"deeptune-{cfg.tool}",
    )
    handle = RunHandle(thread, log_q, done_q, state, None)
    thread.start()
    return handle


def tool_argv(cfg: tools.ToolConfig, extra: Optional[list] = None, leading: Optional[list] = None) -> list[str]:
    """A tool's argv with `extra` flags placed before a trailing remainder flag (select_model.py --deeptune_args must
    stay last, as it takes every word after it), and `leading` words first (report.py reads compare there)."""
    argv = tools.build_tool_argv(cfg)
    extra, leading = list(extra or []), list(leading or [])
    remainder = next((opt.flag for opt in cfg.spec.specs if opt.remainder and opt.flag in argv), None)
    if remainder is None:
        return leading + argv + extra
    at = argv.index(remainder)
    return leading + argv[:at] + extra + argv[at:]


def _infer_process(
    args: list[str],
    log_q: "queue.Queue[str]",
    done_q: "queue.Queue[DoneResult]",
    state: _ProcessState,
    record_dir: Optional[Path] = None,
) -> None:
    _worker_process(INFER_SCRIPT, "--infer-worker", "Inference",
                    "Starting inference. The first import (torch/transformers) can take a moment...\n",
                    args, log_q, done_q, state, '', record_dir)


def _worker_process(
    script: Path,
    worker_sentinel: str,
    name: str,
    start_message: str,
    args: list[str],
    log_q: "queue.Queue[str]",
    done_q: "queue.Queue[DoneResult]",
    state: _ProcessState,
    tool: str = '',
    record_dir: Optional[Path] = None,
    module: str = '',
    cwd: Optional[Path] = None,
) -> None:
    """Same subprocess/streaming/cancellation shape as _run_process, minus
    the desktop-sessions log file and deeptune-*-run-folder bookkeeping
    that only apply to deeptune.py's training output layout -- infer.py and
    track.py write directly into their --out folder, with no per-run
    subfolder of their own."""
    process: Optional[subprocess.Popen[str]] = None
    result: DoneResult = ('error', 'Run did not finish.')
    started = datetime.now(timezone.utc).isoformat()
    devices: dict = {'device': _device}

    def emit(chunk: str) -> None:
        try:
            log_q.put_nowait(chunk)
        except queue.Full:
            try:
                log_q.get_nowait()
            except queue.Empty:
                pass
            log_q.put_nowait(chunk)

    try:
        if state.cancel_requested.is_set():
            result = ('cancelled', 'Run cancelled.')
            return
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        _apply_device(env)
        devices.update(device_record(env))
        emit(device_line(env))
        emit(start_message)
        # A frozen build runs every tool through one sentinel, so it also needs the tool's name; a checkout runs the script.
        frozen = getattr(sys, "frozen", False)
        cmd, run_cwd = _worker_command(script, worker_sentinel, [tool, *args] if tool and frozen else args, module, cwd)
        process = subprocess.Popen(
            cmd,
            cwd=run_cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=-1,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )
        with state.lock:
            state.process = process
        state.stop_if_requested()
        if process.stdout is not None:
            with process.stdout:
                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                while chunk := process.stdout.read1(4096):
                    emit(decoder.decode(chunk))
                emit(decoder.decode(b'', final=True))
        code = process.wait()
        if state.cancel_requested.is_set():
            result = ('cancelled', 'Run cancelled.')
        elif code == 0:
            result = ('success', '')
        else:
            result = ('error', f'{name} exited with code {code}. See the run log for details.')
    except BaseException as exc:
        if process is not None and process.poll() is None:
            _terminate_process(process)
        if state.cancel_requested.is_set():
            result = ('cancelled', 'Run cancelled.')
        else:
            result = ('error', f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}')
    finally:
        if record_dir is not None:  # what ran, where and on which device, beside the outputs
            try:
                # a folder gets desktop-run.json; a .json path is the record file itself (tools.run_record_path)
                record = Path(record_dir) if Path(record_dir).suffix == '.json' else Path(record_dir) / 'desktop-run.json'
                gc.write_json(record, {
                    'status': result[0], 'message': result[1], 'started': started,
                    'finished': datetime.now(timezone.utc).isoformat(), 'script': Path(script).name, 'argv': args, **devices})
            except OSError as exc:
                emit(f'Could not save run status: {exc}\n')
        done_q.put(result)
