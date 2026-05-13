# Drain reason logger

## Overview

- `watch_drain_reasons.sh` watches the union of nodes visible in the `all` and `dev` partitions.
- It records a log entry only when a node newly enters a watched drain-like state such as `drain`, `drain*`, `drng`, or `drng*`.
- For each new drain event it runs `scontrol show node <node>`, extracts `Reason=...`, and looks for `JobId=<id>`.
- When a job id is present in the drain reason, it runs `sacct` and logs `JobID`, `JobName`, `User`, `State`, `Start`, and `End`.
- It also snapshots running jobs from `squeue` and remembers ended jobs by node until that node either successfully starts a later job or enters a watched drain-like state.
- When a node drains, the log includes remembered jobs that last ran on that node, so they can be considered as possible sources of invalid node state.
- It writes persistent state and the append-only drain event log under `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger` by default.

## Run manually

```bash
bash "$SOOFI_REPO/scripts/cluster_watch/drain_logger/watch_drain_reasons.sh"
```

Override partitions or watched states:

```bash
PARTITIONS='all,dev' \
WATCH_STATES_CSV='drain,drain*,drng,drng*,down,down*' \
LOG_FILE="$HOME/drain-events.log" \
bash "$SOOFI_REPO/scripts/cluster_watch/drain_logger/watch_drain_reasons.sh"
```

Enable optional auto-undrain:

```bash
AUTO_UNDRAIN_ENABLED=true \
AUTO_UNDRAIN_STATE_FILE="$HOME/.local/state/soofi-cluster-watch/drain-logger/auto_undrain_state.psv" \
bash "$SOOFI_REPO/scripts/cluster_watch/drain_logger/watch_drain_reasons.sh"
```

When auto-undrain is enabled, the watcher runs `sudo scontrol update "NodeName=<node>" State=RESUME` for newly drained nodes unless that node has been temporarily blocked. A node is blocked after it re-enters a watched drain-like state in each of the next two service activations after an auto-undrain. The block is lifted only after the node is observed outside the watched drain-like states for two later activations.

## Log format

Each detected transition appends a block like:

```text
=== 2026-04-08T19:10:00+00:00 ===
Node: dgx-3nb-19-24
Partitions: all
State transition: mix- -> drain
Reason: Kill task failed (JobId=31752 StepId=4) [root@2026-04-08T18:59:59]
JobId: 31752
sacct: JobID=31752 | JobName=... | User=... | State=FAILED | Start=... | End=...
Remembered jobs on node before drain:
  - JobID=31740 | JobName=... | User=... | State=FAILED | Start=... | End=...
```

## `systemd --user` setup

Install the user units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/cluster_watch/drain_logger/drain-logger.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/cluster_watch/drain_logger/drain-logger.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now drain-logger.timer
systemctl --user list-timers drain-logger.timer
```

Inspect status and logs:

```bash
systemctl --user status drain-logger.service
systemctl --user status drain-logger.timer
journalctl --user -u drain-logger.service -f
```

Trigger the service manually:

```bash
systemctl --user start drain-logger.service
```

Disable or uninstall the user units:

```bash
systemctl --user disable --now drain-logger.timer
rm ~/.config/systemd/user/drain-logger.service
rm ~/.config/systemd/user/drain-logger.timer
systemctl --user daemon-reload
systemctl --user reset-failed
```

## Notes

- `run_drain_logger_with_systemd.sh` sources `~/.bashrc` and sets Slurm binary defaults for minimal `systemd --user` environments, including `sinfo`, `scontrol`, `squeue`, and `sacct`.
- The shipped service assumes the repo lives at `$HOME/dev/SoofiTraining`; edit `ExecStart=` if your clone lives elsewhere.
- The append-only event log defaults to `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger/drain_events.log`.
- Running and recently ended job/node memory defaults to `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger/job_node_memory.psv`.
- Auto-undrain is off by default. Set `AUTO_UNDRAIN_ENABLED=true` to enable it.
- Auto-undrain state defaults to `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch/drain-logger/auto_undrain_state.psv`.
- Override the `sudo` binary with `AUTO_UNDRAIN_SUDO_BIN` if your environment needs a non-default path.
- The first run creates the state file and does not backfill older drain events.
