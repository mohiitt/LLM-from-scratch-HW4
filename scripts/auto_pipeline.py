#!/usr/bin/env python3
"""Unattended HW4 pipeline: baseline → ablation → select → stack → loo → compression.

Waits for any already-running nanolm.sweep/train before starting a stage.
Retries transient failures. Auto-selects ≤2 techniques by paired Δbpb.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import hw4  # noqa: E402

LOG = ROOT / "logs" / "auto_pipeline.log"
STATE = ROOT / "checkpoints" / "auto_pipeline.json"
PIDFILE = ROOT / "checkpoints" / "auto_pipeline.pid"
MAX_RETRIES = 3
TECHNIQUES = ("leaky_relu2", "depth_recur", "residual_center")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{hw4.now()}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def save_state(**kwargs) -> None:
    cur = hw4.read_json(STATE, {}) or {}
    cur.update(kwargs)
    cur["updated_at"] = hw4.now()
    hw4.write_json(STATE, cur)


def env() -> dict:
    e = os.environ.copy()
    e["NANOLM_DIR"] = str(hw4.llm_dir())
    e["PYTHONPATH"] = str(hw4.llm_dir()) + os.pathsep + e.get("PYTHONPATH", "")
    # Reduce MPS allocator fragmentation pressure on 16GB machines
    e.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    return e


def pgrep_patterns(patterns: list[str]) -> list[int]:
    try:
        out = subprocess.check_output(["ps", "-ax", "-o", "pid=,command="], text=True)
    except subprocess.CalledProcessError:
        return []
    pids = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            pid_s, cmd = line.split(None, 1)
        except ValueError:
            continue
        if any(p in cmd for p in patterns) and "auto_pipeline.py" not in cmd:
            try:
                pids.append(int(pid_s))
            except ValueError:
                pass
    return pids


def wait_for_existing_training(poll_sec: int = 30) -> None:
    """Do not start a second train on 16GB; wait out orphaned sweep/train."""
    while True:
        pids = pgrep_patterns(["nanolm.train", "nanolm.sweep", "nanolm.compress"])
        if not pids:
            return
        log(f"waiting for existing nanolm jobs: pids={pids}")
        save_state(state="waiting_existing", pids=pids)
        time.sleep(poll_sec)


def clear_stale_lock() -> None:
    lock = ROOT / "checkpoints" / "hw4_runner.lock"
    if not lock.is_file():
        return
    old = hw4.read_json(lock, {}) or {}
    pid = old.get("pid")
    alive = False
    if isinstance(pid, int):
        try:
            os.kill(pid, 0)
            alive = True
        except ProcessLookupError:
            alive = False
        except PermissionError:
            alive = True
    if alive:
        # If lock owner is alive but not our expected runner and no train, still leave it
        log(f"lock held by live pid={pid}")
        return
    log(f"removing stale lock from pid={pid}")
    lock.unlink(missing_ok=True)


def run_hw4(*args: str, retries: int = MAX_RETRIES) -> None:
    cmd = [str(hw4.python_bin()), str(ROOT / "scripts" / "hw4.py"), *args]
    for attempt in range(1, retries + 1):
        wait_for_existing_training()
        clear_stale_lock()
        log(f"exec attempt {attempt}/{retries}: {' '.join(args)}")
        save_state(phase=" ".join(args), attempt=attempt, state="running")
        p = subprocess.run(cmd, cwd=ROOT, env=env())
        if p.returncode == 0:
            save_state(phase=" ".join(args), attempt=attempt, state="ok")
            return
        log(f"command failed rc={p.returncode}; recovering")
        save_state(phase=" ".join(args), attempt=attempt, state=f"failed_rc_{p.returncode}")
        # If a child train/sweep is still running, wait rather than stacking retries
        wait_for_existing_training()
        clear_stale_lock()
        try:
            subprocess.run(
                [str(hw4.python_bin()), str(ROOT / "scripts" / "hw4.py"), "doctor"],
                cwd=ROOT,
                env=env(),
                check=False,
            )
            if any(x in args for x in ("ablation", "stack", "loo")):
                subprocess.run(
                    [str(hw4.python_bin()), str(ROOT / "scripts" / "hw4.py"), "feature-install"],
                    cwd=ROOT,
                    env=env(),
                    check=False,
                )
        except Exception as ex:
            log(f"recovery helper error: {ex}")
        time.sleep(min(30 * attempt, 120))
    raise RuntimeError(f"Failed after {retries} retries: {' '.join(args)}")


def auto_select() -> list[str]:
    runs = hw4.all_runs_for("ablation")
    summary = hw4.aggregate(runs)
    by = {r["name"]: r for r in summary}
    baseline = by.get("baseline")
    if not baseline:
        raise RuntimeError("baseline missing from ablation analysis")

    scored = []
    for name in TECHNIQUES:
        row = by.get(name)
        if not row:
            continue
        delta = row.get("paired_delta")
        if delta is None or (isinstance(delta, float) and delta != delta):
            delta = float(row["mean_val_bpb"]) - float(baseline["mean_val_bpb"])
        scored.append((name, float(delta), row))

    scored.sort(key=lambda t: t[1])  # more negative = better
    chosen = []
    for name, delta, _row in scored:
        if delta < 0:
            chosen.append(name)
        if len(chosen) >= 2:
            break
    if not chosen:
        chosen = [scored[0][0]]
        log(f"no improving arms; selecting least-worse: {chosen[0]} (Δ={scored[0][1]:+.5f})")
    else:
        log(
            "auto-select by paired Δbpb: "
            + ", ".join(f"{n} Δ={d:+.5f}" for n, d, _ in scored)
            + f" → {chosen}"
        )

    hw4.write_json(
        ROOT / "checkpoints" / "auto_selection.json",
        {
            "features": chosen,
            "scored": [{"name": n, "paired_delta": d} for n, d, _ in scored],
            "policy": "at most 2 improving arms by paired mean Δbpb; LOO reuse preferred",
            "selected_at": hw4.now(),
        },
    )
    return chosen


def ensure_selection() -> None:
    if hw4.selection():
        log(f"selection already set: {hw4.selection()}")
        return
    feats = auto_select()
    hw4.select_features(feats)
    log(f"selected features: {feats}")


def write_pid() -> None:
    PIDFILE.parent.mkdir(parents=True, exist_ok=True)
    PIDFILE.write_text(str(os.getpid()) + "\n")


def main() -> int:
    os.chdir(ROOT)
    os.environ.setdefault(
        "NANOLM_DIR",
        "/Users/mohit/LLM-from-scratch-HW1/DeepDataMiningLearning/DeepDataMiningLearning/llm",
    )
    # Ignore SIGHUP so agent-shell teardown cannot kill the pipeline mid-stage.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    write_pid()
    log("=== auto pipeline start ===")
    save_state(state="starting", pid=os.getpid())

    try:
        # If a prior sweep is still running, let it finish; hw4 --reclaim will resume.
        wait_for_existing_training()

        if not hw4.completion("baseline")["complete"]:
            run_hw4("run", "baseline")
        else:
            log("baseline already complete")

        if not hw4.completion("ablation")["complete"]:
            run_hw4("run", "ablation")
        else:
            log("ablation already complete")

        ensure_selection()

        if not hw4.completion("stack")["complete"]:
            run_hw4("run", "stack")
        else:
            log("stack already complete")

        loo_section = ROOT / "report" / "sections" / "loo.md"
        loo_reuse = ROOT / "checkpoints" / "loo_reuse.json"
        if not loo_section.is_file() or (
            len(hw4.selection()) <= 2 and not loo_reuse.is_file()
        ):
            run_hw4("run", "loo")
        else:
            log("loo already complete")

        if not hw4.completion("compression")["complete"]:
            run_hw4("run", "compression")
        else:
            log("compression already complete")

        subprocess.run(
            [str(hw4.python_bin()), str(ROOT / "scripts" / "hw4.py"), "package", "--include-logs"],
            cwd=ROOT,
            env=env(),
            check=False,
        )
        subprocess.run(
            [str(hw4.python_bin()), str(ROOT / "scripts" / "hw4.py"), "report"],
            cwd=ROOT,
            env=env(),
            check=False,
        )
        save_state(state="completed")
        log("=== auto pipeline completed successfully ===")
        return 0
    except Exception as ex:
        log(f"FATAL: {ex}\n{traceback.format_exc()}")
        save_state(state="fatal", error=str(ex))
        return 2


if __name__ == "__main__":
    sys.exit(main())
