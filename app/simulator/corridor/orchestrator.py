"""Subprocess orchestrator — spawn existing per-utility simulator CLIs.

Does not rewrite generators. One child process per utility (separate DB sessions).
Ctrl+C / SIGTERM stops all children.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from typing import IO, Callable, TextIO

from app.core.logging import get_logger
from app.simulator.corridor.registry import (
    ChildRunOptions,
    UtilitySimSpec,
    build_child_argv,
    resolve_specs,
)

logger = get_logger(__name__)


@dataclass
class ChildHandle:
    spec: UtilitySimSpec
    argv: list[str]
    process: subprocess.Popen[str]
    exit_code: int | None = None


@dataclass
class OrchestratorResult:
    children: list[ChildHandle] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        if not self.children:
            return False
        return all(c.exit_code == 0 for c in self.children)


def _creation_kwargs() -> dict:
    """Prefer a new process group so the master can signal children cleanly."""
    if sys.platform == "win32":
        # CREATE_NEW_PROCESS_GROUP lets us interrupt children independently of the console.
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def _pipe_reader(
    utility: str,
    stream: IO[str] | None,
    *,
    sink: TextIO,
    label: str,
) -> None:
    if stream is None:
        return
    try:
        for line in stream:
            text = line.rstrip("\n")
            sink.write(f"[{utility}|{label}] {text}\n")
            sink.flush()
    except Exception:
        logger.exception("Failed reading %s stream for %s", label, utility)


def _stop_child(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, OSError, ValueError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            if sys.platform != "win32":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
        except (ProcessLookupError, OSError):
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def run_corridor(
    options: ChildRunOptions,
    *,
    utilities: list[str] | None = None,
    python_executable: str | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    popen: Callable[..., subprocess.Popen[str]] | None = None,
) -> OrchestratorResult:
    """
    Spawn selected utility simulators as subprocesses and wait until they exit
    (or until interrupted).
    """
    out = stdout or sys.stdout
    err = stderr or sys.stderr
    py = python_executable or sys.executable
    spawn = popen or subprocess.Popen

    specs = resolve_specs(utilities)
    handles: list[ChildHandle] = []
    readers: list[threading.Thread] = []

    def _shutdown(_signum=None, _frame=None) -> None:  # type: ignore[no-untyped-def]
        logger.warning("Corridor master received stop signal — stopping children")
        for handle in handles:
            _stop_child(handle.process)

    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        signal.signal(signal.SIGTERM, _shutdown)
    except (ValueError, OSError):
        # SIGTERM may be unavailable in some embedded contexts.
        previous_sigterm = None

    try:
        for spec in specs:
            argv = build_child_argv(spec, options, python_executable=py)
            logger.info("Starting %s: %s", spec.name, " ".join(argv))
            out.write(f"[corridor] start {spec.name}: {' '.join(argv)}\n")
            out.flush()
            proc = spawn(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                **_creation_kwargs(),
            )
            handle = ChildHandle(spec=spec, argv=argv, process=proc)
            handles.append(handle)
            t_out = threading.Thread(
                target=_pipe_reader,
                args=(spec.name, proc.stdout),
                kwargs={"sink": out, "label": "out"},
                daemon=True,
                name=f"corridor-{spec.name}-stdout",
            )
            t_err = threading.Thread(
                target=_pipe_reader,
                args=(spec.name, proc.stderr),
                kwargs={"sink": err, "label": "err"},
                daemon=True,
                name=f"corridor-{spec.name}-stderr",
            )
            t_out.start()
            t_err.start()
            readers.extend([t_out, t_err])

        for handle in handles:
            code = handle.process.wait()
            handle.exit_code = code
            if code == 0:
                logger.info("%s finished ok", handle.spec.name)
                out.write(f"[corridor] {handle.spec.name} exit=0\n")
            else:
                logger.error("%s exited with code %s", handle.spec.name, code)
                err.write(f"[corridor] {handle.spec.name} exit={code}\n")
            out.flush()
            err.flush()
    finally:
        for handle in handles:
            if handle.process.poll() is None:
                _stop_child(handle.process)
            if handle.exit_code is None:
                handle.exit_code = handle.process.poll()
        for thread in readers:
            thread.join(timeout=1.0)
        signal.signal(signal.SIGINT, previous_sigint)
        if previous_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, previous_sigterm)
            except (ValueError, OSError):
                pass

    return OrchestratorResult(children=handles)


__all__ = [
    "ChildHandle",
    "OrchestratorResult",
    "run_corridor",
]
