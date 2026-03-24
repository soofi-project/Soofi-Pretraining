# Handling Loss Spikes and Skipping Iterations

This note summarizes how Megatron-Bridge detects loss spikes and how to skip problematic iterations on reruns.

**Overview**
- Megatron-Bridge includes a rerun state machine that can detect NaN loss and loss spikes.
- You can skip known-bad iterations on a rerun while keeping the dataloader in sync.
- Checkpointing provides rollback to the last good state.

**1. Enable Loss Spike Detection**

Enable the rerun state machine in your training config:

```python
from megatron.bridge.training.config import RerunStateMachineConfig

config.rerun = RerunStateMachineConfig(
    check_for_spiky_loss=True,
    spiky_loss_factor=10.0,  # flags loss > 10x max observed
    check_for_nan_in_loss=True,
    rerun_mode="validate_results",  # or "disabled" / "report_determinism_stats"
)
```

Guidance:
- Default `spiky_loss_factor` is 10.0.
- For very large models (70B+), increase to 15-20.

**2. Skip Problematic Iterations**

Once you know which iterations caused spikes, add them to `iterations_to_skip`:

```python
config.train.iterations_to_skip = [42, 105, 207]
```

When an iteration is skipped:
- `_dummy_train_step()` still consumes data from the iterator to keep it in sync.
- No forward/backward/optimizer update is performed.
- Skipped samples are tracked in `train_state.skipped_train_samples` and logged to TensorBoard.

**Workflow**
1. Enable spike detection with `check_for_spiky_loss=True`.
2. Enable per-sample loss logging (`log_per_sample_loss=True` in the loss functions) to identify bad samples. These are logged to JSONL.
3. When a spike is detected, the rerun state machine can re-run to validate whether it is data-related or a transient fault.
4. On the next run, add the bad iterations to `iterations_to_skip`.
5. Use checkpointing to roll back to the last good checkpoint before the spike.

**Limitations**
- There is no fully automatic "detect spike -> rollback -> skip -> resume" pipeline out of the box.
- To automate this, wire the rerun state machine exit codes (16/17) into your job scheduler to reload from the last good checkpoint and set `iterations_to_skip`.

**Relevant Files**
- Config: `src/megatron/bridge/training/config.py` (rerun + skip config)
- Skip logic: `src/megatron/bridge/training/train.py`
- Loss detection: `src/megatron/bridge/training/losses.py`
- Full resiliency docs: `docs/training/resiliency.md`
