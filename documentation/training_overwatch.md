# Training Overwatch

## Thinks to keep an eye on

- Is the training still running?
  - `squeue`, logs still updating, W&B
- Remaining storage on /data via `df -h | grep /data$`.
- Is the checkpoint backup to OTC happening automatically as it should be.
  - Checkpoints should appear somewhere under `/obs/checkpoints`.
  - For access to the obs group, write to `soofi.support@l3s.de`.
  - Note that jobs may be just be waiting in the queue for the dev nodes.
- Is the checkpoint conversion happening automatically as it should be.
  - Converted checkpoints should appear somewhere under `/data/results/hf_exports`.
  - Logs under `/data/results/hf_exports/logs`.
  - Note that jobs (in particular for Nemotron 3 Nano/Super checkpoints) may be just be waiting in the queue for the dev nodes.


## Description of the Training Setup

- Repo: [https://github.com/Modalities/SoofiTraining](https://github.com/Modalities/SoofiTraining)
- SLURM scripts and configuration files for the different training setups are located in the corresponding subdirectories of pretrainig.
  - Currently, the relevant one is `08_nemotron_3_nano_on_20T`.
- Results and logs are written to the corresponding subdirectory in `/data/results`.
  - Currently, the relevant location is `/data/results/nemotron-3-nano_on_20T_tokens/the-big-run-4`.
- When the job starts, copies of these Scripts is created in the result/experiment directory.
  - These copies are your go to source of information which setup was actually run.
- The following environment variables must be set in your `~/.bashrc` for running the training:
  - A `WANDB_API_KEY` being able to log to the soofi-exchange team.
  - The teams alert url as `TEAMS_ALERT_URL`.
- Additionally, these variables might be needed for other scripts or situations in this repo:
  - `HF_TOKEN` if a training is being run without offline mode and requires authentication (either for protected ressource like Llama model files or because our outgoing IP got rate limited).
  - `HTTP_PROXY='http://10.130.0.8:3128/'` and `HTTPS_PROXY='http://10.130.0.8:3128/'` are generally recommended to be added.
  - `PATH="$HOME/bin:$PATH"` when using rclone (see corresponding docs).
  - `SOOFI_REPO` is used by some scripts ans should point to the checked out repo (e.g. `SOOFI_REPO="$HOME/dev/SoofiTraining"`).


## Handling Training Crashes

### Steps

1. Detect crash, e.g. via Teams Alert.
2. Find cause:
  - Check `sinfo` and `squeue` for cluster status.
  - Check logs, i.e. the `.out.log` and `.err.log` (if this one exists) files in the corresponding result directory.
  - Check if `/data` is full. In this case, the logs might be cut off as well.
3. Fix the problem:
  - If `/data` is full, checkpoints might have to be deleted. Only delete checkpoints covered by backups to OTC and already converted to HuggingFace.
    - Always leave at least the last few checkpoints in place!
    - NOTE: Currently, we are checkpointing Nano every 1000 steps instead of the intended every 4000 steps. Those "inbetween" checkpoints can be deleted without backup to OTC or conversion and should be the preferred targets of deletion. We'll probably soon switch back to checkpointing every 4000 steps.
  - If nodes are down or in drain: Raise a ticket with Telekom. Note down the down time plus the time of the last checkpoint (also in the ticket). Ideally, cc Simon and the other pretraining team members in the ticket.
    - Note: If the nodes are in drain, it might be possible to fix them ourselves.
    - Typically, the job would be requed automatically in this case.
  - If the job crashed with some random error, it will probably restart automatically through the job array. In this case, observe if it works correctly now.
3. Reshedule the job if necessary:
  - Before restarting, copy the content of the previous run's script and config files over the files in SoofiTraining. This ensures that local changes of the person who ran it lastly are not lost and that the same setup is run again.
  - Reschedule the job via `sbatch slurm_script.sh` in the corresponding pretraining subdirectory.
  - If the nodelist was changed, update it in `/data/results/mission_control/node_watch_list.txt` as well to ensure that the correct nodes are monitored.

### Fixing drain issues ourselves

- Check the nodes status via `sinfo -N -l` and `scontrol show node <nodenames>`.
- If the nodes are in drain, check the reason. If it is something that can be fixed by ourselves or ignored, try undraining the nodes via `sudo scontrol update NodeName=<nodenames> State=RESUME` or via `scripts/undrain_all_nodes.sh`.
- Check if the job is starting up successfully now or if the nodes are going back to drain.
