# Megatron Bridge Resiliency & Best Practices

**Objective:** Understand how to configure a production-grade, multi-month pretraining run using Megatron Bridge with full self-healing capabilities.

---

## 1. Resiliency & Automation (`RerunStateMachineConfig`)
**Source Files:**
*   Core Logic: `megatron/core/rerun_state_machine.py`
*   Initialization: `src/megatron/bridge/training/initialize.py`

The documentation mentions a state machine for handling reruns. We found in `megatron/core/rerun_state_machine.py` (Megatron-LM Core) that it uses a sophisticated multi-stage validation:
1.  **Stage 1 (Initial Run):** Detect failure.
2.  **Stage 2 (In-Place Rerun):** Rerun on same GPU to check for transient hardware errors.
3.  **Stage 3 (Cross-GPU Rerun):** Rerun on a different GPU via checkpoint/resume to isolate persistent hardware errors.

*   **Distinction between Failure Types:** We see it identifies "transient hardware errors" vs "persistent hardware errors" vs "application errors" (reproducible spikes) in `megatron/core/rerun_state_machine.py`'s `validate_result` method.
*   **Automated Mitigation:** If a loss spike is reproducible across different GPUs (Stage 3), the code marks it as a "Correct result (but possible Application error)". If `fatal=False`, it simply **continues** training (see logic in `validate_result` around line 699).
    *   **Question:** Why is the default to continue? In a multi-month run, a reproducible spike often precedes a total collapse (NaN). Can we configure the state machine to automatically **roll back and skip** the problematic data indices instead of just continuing?
*   **RNG Consistency:** We observed `init_rerun_state` in `src/megatron/bridge/training/initialize.py` (Megatron Bridge) saves/restores RNG tracker states.
    *   **Question:** Does this guarantee bit-level determinism during the Stage 2/3 reruns?

## 2. Numerical Stability (`check_for_spiky_loss`)
**Source Files:**
*   Loss Calculation: `src/megatron/bridge/training/losses.py`
*   Validation Logic: `megatron/core/rerun_state_machine.py`

*   **Mathematical Heuristic:** We found `SPIKY_LOSS_FACTOR = 10` hardcoded in `src/megatron/bridge/training/losses.py` (Megatron Bridge). The `is_unexpectedly_large` method in `megatron/core/rerun_state_machine.py` uses this factor against a moving max value over 100 samples.
    *   **Question:** Doesn't this value depend on the network architecture and size chosen? Is there a way to make this factor dynamic or scheduler-aware?

## 3. Production Tooling & Orchestration
**Source Files:**
*   In-Process Restart: `src/megatron/bridge/training/inprocess_restart.py`
*   Configuration: `src/megatron/bridge/training/config.py` (`InProcessRestartConfig`)
*   Profiling Implementation: `src/megatron/bridge/training/profiling.py`
*   Profiling Configuration: `src/megatron/bridge/training/config.py` (`ProfilingConfig`)

*   **In-Process Restart:** We noticed `megatron.bridge` supports `InProcessRestartConfig` which wraps the training loop using `nvidia_resiliency_ext.inprocess` (see `src/megatron/bridge/training/inprocess_restart.py`).
    *   **Question:** How does this relate to the SLURM-level requeue? Does it handle "soft" errors (like NCCL timeouts) internally without releasing the SLURM allocation?
    *   **Question:** What are the hardware requirements for `nvidia_resiliency_ext`? Does it require specific driver versions or InfiniBand configurations to successfully "clean up" a hung process group in-place?
*   **Orchestration Layer:** Does NVIDIA recommend using the high-level NeMo Framework Launcher to manage SLURM jobs and restarts, or is Megatron Bridge designed to be the primary orchestrator for resiliency?
*   **Reference Recipes:** Is there a YAML or reference Python recipe that enables all resiliency features (async checkpointing, heartbeat monitoring, loss checks) in one place?
*   **Health Monitoring:** Are there sidecar tools (daemons) recommended for detecting NCCL hangs or GPU bus errors before they lead to a full cluster crash?
*   **Network & Performance Monitoring (`ProfilingConfig`):** The codebase supports `nsys` (Nsight Systems) and PyTorch Profiler via `ProfilingConfig`. We did not find specific "network health" monitors (like packet loss counters or NCCL bandwidth gauges) built directly into the Bridge.
    *   **Question:** Does NVIDIA recommend running a sidecar (like `dcgm-exporter` or a NCCL flight recorder) for real-time network health monitoring during the run?
    *   **Question:** Are there any specific `nsys` profiling recipes (e.g., specific trace options) that you find most useful for debugging stragglers in this specific framework?

## 4. Operational Best Practices
**Source Files:**
*   Config Loading: `src/megatron/bridge/models/hf_pretrained/safe_config_loader.py`
*   Reference Recipes: `src/megatron/bridge/recipes/llama.py`
*   Exit Codes: `megatron/core/rerun_state_machine.py`

*   **Air-Gapped/Cached Runs:** For long-term runs, what is the best practice for localizing Hugging Face configs/tokenizers to prevent network timeouts from failing a resume? (We noted `src/megatron/bridge/models/hf_pretrained/safe_config_loader.py` has retry logic but requires initial access). Currently we download and cache the relevant files (see scripts/download_tokenizer.sh).
    *   **Question:** What is the recommended approach?

*   **Performance vs. Stability:** For a multi-month run, what `precision_config` settings (e.g., FP8, BF16-mixed) are currently considered the most stable for Llama 3 architectures? (See `src/megatron/bridge/recipes/llama.py` for default configs).
*   **Exit Codes:** We observed in `megatron/core/rerun_state_machine.py` that the system uses **Exit Code 17** (`EXIT_CODE_FAILED_ON_RESULT_VALIDATION`) for validation failures and **Exit Code 16** (`EXIT_CODE_RESUME_TO_DISAMBIGUATE`) for cross-node checks.
    *   **Question:** How should our SLURM launch script intercept and handle these specific exit codes to ensure the correct requeue behavior? Example SLURM scripts would be useful. 

## 5. Data Preprocessing
*   **Shuffling** We found documentation on data preprocessing [here](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/tutorials/data/dclm), where it is stated to shuffle the `.jsonl` files before they are preprocessed to `bin/idx` format. However, to our understanding, the samples in `GPTDataset` are shuffled anyway using the `shuffle_index`.
    * **Question:** Is our understanding correct? Is it redundant to shuffle the `.jsonl` files the samples are shuffled anyway during pretraing?
*   **Preprocessing Performance**  
    * When using e.g. 32 workers with `Megatron-LM/tools/preprocess_data.py`, most of the workers seem to idle. 
        * **Question:** What could be the reasons for idling processes? How can we improve CPU utilization?
    * We compared also the preprocessing time   of Megatron-LM to Modalities using the `time` command:  
        Modalities (using all CPUs by default):
        ```
        real    5m10.994s
        user    737m22.042s
        sys     9m18.960s
        ```
        Megatron with 32 workers:
        ```
        real    35m54.626s
        user    484m28.637s
        sys     13m23.189s
        ```
        Besides Megatron having a lower total CPU usage time (`user` + `sys`), the wall clock time is 7 times slower (`real`). Increasing the number of workers does not seem to help. 
        * **Question:** How can we lower `real`?

*   **Merging Datasets**
    Our pretraining dataset consists of multiple `.jsonl` files.
    * **Question:** What is the preferred order of merging and preprocessing datasets for pretraining? 

    We found multiple ways to do this:
    * Option A: According to this [tutorial](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/tutorials/data/dclm#merging-files), multiple `.jsonl` should first be merged into a single one, which is then preprocessed to `bin/idx` and used in pretraining
    * Option B: Preprocess each `.jsonl` file separately and then use [merge_datasets.py](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/merge_datasets.py) to merge the `bin/idx` files into a single file
    * Option C: Preprocess each `.jsonl` file separately and just pass the multiple `bin/idx` to Megatrons [`BlendedDataset`](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/apidocs/core/core.datasets.blended_dataset.html#module-core.datasets.blended_dataset) without merging them beforehand


Based on the nvcr.io/nvidia/nemo:25.11.nemotron_3_nano docker container image. 

## 6. Straggler Detection (`NVRx` vs. Native)
**Source Files:**
*   Manager Implementation: `src/megatron/bridge/training/nvrx_straggler.py`
*   Configuration: `src/megatron/bridge/training/config.py` (`NVRxStragglerDetectionConfig`, `StragglerDetectionConfig`)
*   Integration: `src/megatron/bridge/training/train.py` (calls `check_nvrx_straggler_detection`)
*   State Management: `src/megatron/bridge/training/state.py` (holds `nvrx_straggler_manager`)

We found two distinct straggler detection mechanisms in the codebase:
1.  **Native `StragglerDetector`:** Configured via `StragglerDetectionConfig` (field `straggler`). It seems to be a lightweight, timer-based logger used in `maybe_report_stragglers`.
2.  **NVRx Straggler Detection:** Configured via `NVRxStragglerDetectionConfig` (field `nvrx_straggler`). This uses `nvidia_resiliency_ext` and wraps the `train_step`. It has options like `calc_relative_gpu_perf` and `calc_individual_gpu_perf` with configurable thresholds (default 0.7).

*   **Integration:** In `train.py`, the `NVRx` manager is checked at the end of every step. If `stop_if_detected=True`, it triggers a checkpoint and exits.
    *   **Question:** Which mechanism is recommended for production Llama 3 (approx 70/100B parameter model) pretraining? Is `nvidia_resiliency_ext` required for the "advanced" detection?
    *   **Question:** The default `gpu_relative_perf_threshold` is 0.7. Is this too aggressive/conservative for large-scale runs?
    *   **Question:** If `stop_if_detected` is set to `True`, does the `rerun_state_machine` handle the restart automatically, or does it rely on SLURM to requeue the job?
    *   **Question:** Does `nvidia_resiliency_ext` provide diagnostics to identify *which* component (compute vs. comms) is causing the straggler behavior?
    *   **Question:** Do you have a reference script where this feature is being used? 

## 7. Async Checkpointing (`CheckpointConfig`)
**Source Files:**
*   Implementation: `src/megatron/bridge/training/checkpointing.py` (see `maybe_finalize_async_save`, `schedule_async_save`)
*   Configuration: `src/megatron/bridge/training/config.py` (`CheckpointConfig`)

*   **Support:** We confirmed that Megatron Bridge supports asynchronous checkpointing via `AsyncCallsQueue`.
*   **Requirements:**
    *   `async_save: True` in `CheckpointConfig`.
    *   `ckpt_format: "torch_dist"` (Distributed Checkpointing) is strictly required.
    *   `use_persistent_ckpt_worker: True` (default) is recommended for efficiency.
*   **Implementation:** The code uses background threads/processes to offload the disk I/O, allowing training to proceed.
    *   **Question:** Are there any known issues with `torch_dist` format compatibility when resuming on a different cluster topology (e.g., changing node count)?

## 8. Evaluating Megatron-Bridge checkpoints with NeMo Evaluator

* The intended way seems to be to host the checkpoint via Nvidia Export-Deploy and using the resulting enpoint in Evaluator.
* **Question**: How to setup Export-Deploy for Megatron-Bridge checkpoints correctly?
* **Question**: Which inference backends work with M-Bridge checkpoints?
