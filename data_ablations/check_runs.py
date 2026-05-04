#!/usr/bin/env python3
"""Snapshot the state of every running data-ablation job.

Reads `squeue` for the user's RUNNING jobs whose name matches
`megatron-bridge-train-qwen-3-1p7b-<mix>` and parses each job's
`/data/data-ablations/results/qwen-3-1p7b-data-ablations-<mix>-<jobid>/logs/slurm-srun-<jobid>.out.log`
to extract current iter, throughput, loss, and validation history.
"""
from __future__ import annotations

import getpass
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

RESULTS_ROOT = Path("/data/data-ablations/results")
JOB_NAME_RE = re.compile(r"^megatron-bridge-train-qwen-3-1p7b-(?P<mix>.+)$")

ITER_RE = re.compile(
    r"iteration\s+(?P<iter>\d+)/\s*(?P<total>\d+).*?"
    r"elapsed time per iteration \(ms\):\s*(?P<ms>[\d.]+).*?"
    r"throughput per GPU \(TFLOP/s/GPU\):\s*(?P<tflops>[\d.]+).*?"
    r"lm loss:\s*(?P<loss>[\d.eE+\-]+).*?"
    r"grad norm:\s*(?P<grad>[\d.eE+\-]+)"
)
VAL_RE = re.compile(
    r"validation loss at iteration (?P<iter>\d+).*?"
    r"lm loss value:\s*(?P<loss>[\d.eE+\-]+)\s*\|\s*"
    r"lm loss PPL:\s*(?P<ppl>[\d.eE+\-]+)"
)


@dataclass
class JobState:
    job_id: str
    mix: str
    elapsed: str           # squeue TIME column (D-HH:MM:SS or HH:MM:SS or MM:SS)
    cur_iter: int | None
    total_iter: int | None
    ms_per_iter: float | None
    tflops: float | None
    loss: float | None
    grad: float | None
    eta: timedelta | None
    val_history: list[tuple[int, float, float]]  # (iter, loss, ppl)
    note: str = ""


def squeue_running() -> list[tuple[str, str, str]]:
    """Return [(job_id, mix, elapsed), ...] for the user's RUNNING ablation jobs."""
    out = subprocess.run(
        ["squeue", "--me", "--noheader", "-t", "RUNNING", "-o", "%i\t%j\t%M"],
        capture_output=True, text=True, check=True,
    ).stdout
    jobs: list[tuple[str, str, str]] = []
    for line in out.strip().splitlines():
        job_id, name, elapsed = line.split("\t")
        m = JOB_NAME_RE.match(name)
        if m:
            jobs.append((job_id, m.group("mix"), elapsed))
    return jobs


def parse_log(path: Path) -> tuple[dict | None, list[tuple[int, float, float]]]:
    """Return (last iter dict, list of unique validation triples)."""
    last_iter: dict | None = None
    vals: dict[int, tuple[float, float]] = {}
    if not path.exists():
        return None, []
    with path.open("r", errors="replace") as fh:
        for line in fh:
            mi = ITER_RE.search(line)
            if mi:
                last_iter = {
                    "iter": int(mi.group("iter")),
                    "total": int(mi.group("total")),
                    "ms": float(mi.group("ms")),
                    "tflops": float(mi.group("tflops")),
                    "loss": float(mi.group("loss")),
                    "grad": float(mi.group("grad")),
                }
                continue
            mv = VAL_RE.search(line)
            if mv:
                vals[int(mv.group("iter"))] = (
                    float(mv.group("loss")),
                    float(mv.group("ppl")),
                )
    return last_iter, [(it, *vals[it]) for it in sorted(vals)]


def collect() -> list[JobState]:
    states: list[JobState] = []
    for job_id, mix, elapsed in squeue_running():
        log = RESULTS_ROOT / f"qwen-3-1p7b-data-ablations-{mix}-{job_id}/logs/slurm-srun-{job_id}.out.log"
        last, vals = parse_log(log)
        st = JobState(
            job_id=job_id, mix=mix, elapsed=elapsed,
            cur_iter=None, total_iter=None, ms_per_iter=None,
            tflops=None, loss=None, grad=None, eta=None,
            val_history=vals,
        )
        if last is None:
            st.note = "no iter logged yet" if log.exists() else "log missing"
        else:
            st.cur_iter = last["iter"]
            st.total_iter = last["total"]
            st.ms_per_iter = last["ms"]
            st.tflops = last["tflops"]
            st.loss = last["loss"]
            st.grad = last["grad"]
            remaining = max(last["total"] - last["iter"], 0)
            st.eta = timedelta(seconds=remaining * last["ms"] / 1000.0)
        states.append(st)
    return sorted(states, key=lambda s: s.mix)


def fmt_eta(td: timedelta | None) -> str:
    if td is None:
        return "-"
    total = int(td.total_seconds())
    d, rem = divmod(total, 86400)
    h, rem = divmod(rem, 3600)
    m, _ = divmod(rem, 60)
    return f"{d}d{h:02d}h{m:02d}m"


def fmt_finish(td: timedelta | None) -> str:
    if td is None:
        return "-"
    return (datetime.now() + td).strftime("%a %H:%M")


def print_table(states: list[JobState]) -> None:
    headers = [
        "mix", "job", "elapsed", "iter", "%", "ms/it", "TFLOP/s",
        "loss", "grad", "ETA", "finish", "last eval (iter→ppl)", "evals",
    ]
    rows = []
    for s in states:
        if s.cur_iter is None:
            rows.append([s.mix, s.job_id, s.elapsed, "-", "-", "-", "-", "-",
                         "-", "-", "-", s.note or "-", "0"])
            continue
        pct = f"{100 * s.cur_iter / s.total_iter:.2f}"
        last_eval = (f"{s.val_history[-1][0]}→{s.val_history[-1][2]:.1f}"
                     if s.val_history else "-")
        rows.append([
            s.mix, s.job_id, s.elapsed,
            f"{s.cur_iter}/{s.total_iter}", pct,
            f"{s.ms_per_iter:.0f}", f"{s.tflops:.0f}",
            f"{s.loss:.4f}", f"{s.grad:.3f}",
            fmt_eta(s.eta), fmt_finish(s.eta),
            last_eval, str(len(s.val_history)),
        ])
    widths = [max(len(str(c)) for c in (h, *col))
              for h, *col in zip(headers, *rows)] if rows else [len(h) for h in headers]
    sep = "  "
    line = sep.join(h.ljust(w) for h, w in zip(headers, widths))
    print(line)
    print(sep.join("-" * w for w in widths))
    for r in rows:
        print(sep.join(str(c).ljust(w) for c, w in zip(r, widths)))


def print_eval_progression(states: list[JobState]) -> None:
    any_eval = any(s.val_history for s in states)
    if not any_eval:
        print("\n(no validation results yet — first eval at iter 5000)")
        return
    print("\nEval PPL progression:")
    iters = sorted({it for s in states for it, *_ in s.val_history})
    header = ["mix"] + [f"@{it}" for it in iters]
    rows = []
    for s in states:
        d = {it: ppl for it, _, ppl in s.val_history}
        rows.append([s.mix] + [f"{d[it]:.1f}" if it in d else "-" for it in iters])
    widths = [max(len(c) for c in col) for col in zip(header, *rows)]
    sep = "  "
    print(sep.join(h.ljust(w) for h, w in zip(header, widths)))
    print(sep.join("-" * w for w in widths))
    for r in rows:
        print(sep.join(c.ljust(w) for c, w in zip(r, widths)))


def main() -> None:
    states = collect()
    if not states:
        print(f"no running ablation jobs for {getpass.getuser()}")
        return
    print(f"snapshot at {datetime.now():%Y-%m-%d %H:%M:%S} — {len(states)} running")
    print_table(states)
    print_eval_progression(states)


if __name__ == "__main__":
    main()
