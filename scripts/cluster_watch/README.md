# Cluster watch alerts

## Overview

- `watch_cluster_nodes.sh` snapshots `sinfo` output for the `all` partition every run and stores the previous state in `${XDG_STATE_HOME:-$HOME/.local/state}/soofi-cluster-watch`.
- It sends a Teams alert when a node newly enters a watched unhealthy state such as `drain`, `drain*`, `down`, `down*`, or `drng`.
- It also sends a Teams alert when a node was `idle` on the previous check and is still `idle` on the current check.
- The watched unhealthy states are configurable through `WATCH_STATES_CSV`, so new states can be added without editing the script.
- `teams_alert.sh` uses `TEAMS_ALERT_URL` and the same adaptive-card pattern as the checkpoint backup alerts.

## Related watcher

- `drain_logger/watch_drain_reasons.sh` logs new drain transitions for nodes in the `all` and `dev` partitions.
- It enriches `Reason=...` entries from `scontrol show node` with `sacct` job details when the reason contains a `JobId=` token.
- See `drain_logger/README.md` for the timer unit and log file setup.

## Run manually

```bash
TEAMS_ALERT_URL='https://example.webhook.office.com/...' \
bash "$SOOFI_REPO/scripts/cluster_watch/watch_cluster_nodes.sh"
```

With additional watched states:

```bash
TEAMS_ALERT_URL='https://example.webhook.office.com/...' \
WATCH_STATES_CSV='drain,drain*,down,down*,drng,fail,fail*' \
bash "$SOOFI_REPO/scripts/cluster_watch/watch_cluster_nodes.sh"
```

## State files

- `last_sinfo_states.tsv` stores the last seen `<node> <tab> <short_state>` entries.
- `last_check_timestamp.txt` stores the previous run timestamp used in alert messages.
- On the first run, the script only creates state files and does not alert, because there is no earlier state to compare against.

## `systemd --user` setup

If `systemctl --user status` works on your system, use the included unit files to run the watcher every 15 minutes.

Install the units:

```bash
mkdir -p ~/.config/systemd/user
cp "$SOOFI_REPO/scripts/cluster_watch/cluster-watch.service" ~/.config/systemd/user/
cp "$SOOFI_REPO/scripts/cluster_watch/cluster-watch.timer" ~/.config/systemd/user/
systemctl --user daemon-reload
```

Enable and start the timer:

```bash
systemctl --user enable --now cluster-watch.timer
systemctl --user list-timers cluster-watch.timer
```

Inspect runs and logs:

```bash
systemctl --user status cluster-watch.service
systemctl --user status cluster-watch.timer
journalctl --user -u cluster-watch.service -f
```

## Notes

- The service calls `run_cluster_watch_with_systemd.sh`, which sources `~/.bashrc` and defaults `SINFO_BIN` to `/cm/local/apps/slurm/current/bin/sinfo` for minimal `systemd` environments.
- The wrapper also sets `SLURM_CONF` and `SLURMDBD_CONF` from common cluster paths when those variables are missing under `systemd --user`.
- The shipped unit assumes the repo is at `$HOME/dev/SoofiTraining`. If your clone lives elsewhere, edit `ExecStart=` in `cluster-watch.service`.
- Export `TEAMS_ALERT_URL` from `~/.bashrc` or another place available to `systemd --user` before enabling the timer.
- If your cluster uses a different Slurm config location, export `SLURM_CONF` explicitly before enabling the timer.
- The alert logic currently treats `idle` separately from unhealthy states so you can extend `WATCH_STATES_CSV` without affecting the persistent-idle alert.

Disable or uninstall the user units:

```bash
systemctl --user disable --now cluster-watch.timer
rm -f ~/.config/systemd/user/cluster-watch.timer
rm -f ~/.config/systemd/user/cluster-watch.service
systemctl --user daemon-reload
systemctl --user reset-failed
```