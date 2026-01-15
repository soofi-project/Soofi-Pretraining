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

*   **In-Process Restart:** We noticed `megatron.bridge` supports `InProcessRestartConfig` which wraps the training loop using `nvidia_resiliency_ext.inprocess` (see `src/megatron/bridge/training/inprocess_restart.py`).
    *   **Question:** How does this relate to the SLURM-level requeue? Does it handle "soft" errors (like NCCL timeouts) internally without releasing the SLURM allocation?
    *   **Question:** What are the hardware requirements for `nvidia_resiliency_ext`? Does it require specific driver versions or InfiniBand configurations to successfully "clean up" a hung process group in-place?
*   **Orchestration Layer:** Does NVIDIA recommend using the high-level NeMo Framework Launcher to manage SLURM jobs and restarts, or is Megatron Bridge designed to be the primary orchestrator for resiliency?
*   **Reference Recipes:** Is there a "Golden YAML" or reference Python recipe that enables all resiliency features (async checkpointing, heartbeat monitoring, loss checks) in one place?
*   **Health Monitoring:** Are there sidecar tools (daemons) recommended for detecting NCCL hangs or GPU bus errors before they lead to a full cluster crash?

## 4. Operational Best Practices
**Source Files:**
*   Config Loading: `src/megatron/bridge/models/hf_pretrained/safe_config_loader.py`
*   Reference Recipes: `src/megatron/bridge/recipes/llama.py`
*   Exit Codes: `megatron/core/rerun_state_machine.py`

*   **Air-Gapped/Cached Runs:** For long-term runs, what is the best practice for localizing Hugging Face configs/tokenizers to prevent network timeouts from failing a resume? (We noted `src/megatron/bridge/models/hf_pretrained/safe_config_loader.py` has retry logic but requires initial access).
*   **Performance vs. Stability:** For a multi-month run, what `precision_config` settings (e.g., FP8, BF16-mixed) are currently considered the most stable for Llama 3 architectures? (See `src/megatron/bridge/recipes/llama.py` for default configs).
*   **Exit Codes:** We observed in `megatron/core/rerun_state_machine.py` that the system uses **Exit Code 17** (`EXIT_CODE_FAILED_ON_RESULT_VALIDATION`) for validation failures and **Exit Code 16** (`EXIT_CODE_RESUME_TO_DISAMBIGUATE`) for cross-node checks.
    *   **Question:** How should our SLURM launch script intercept and handle these specific exit codes to ensure the correct requeue behavior?

Based on the nvcr.io/nvidia/nemo:25.11.nemotron_3_nano docker container image. 

## 5. Data Preprocessing
*   **Shuffling** We found documentation on data preprocessing [here](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/tutorials/data/dclm), where it is stated to shuffle the `.jsonl` files before they are preprocessed to `bin/idx` format. However, to our understanding, the samples in `GPTDataset` are shuffled anyway using the `shuffle_index`. Is our understanding correct?
*   **Preprocessing Performance**  
    * When using e.g. 32 workers with `Megatron-LM/tools/preprocess_data.py`, most of the workers seem to idle. What could be the issue here?  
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
        Besides Megatron having a lower total CPU usage time (`user` + `sys`), the wall clock time is 7 times slower (`real`). Increasing the number of workers does not seem to help. How can we lower `real`?

*   **Merging Datasets**
    What is the preferred order of merging and preprocessing datasets? We found multiple ways to do this:
    * Option A: According to this [tutorial](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/tutorials/data/dclm#merging-files), multiple `.jsonl` should first be merged into a single one, which is then preprocessed to `bin/idx` and used in pretraining
    * Option B: Preprocess each `.jsonl` file separately and then use [merge_datasets.py](https://github.com/NVIDIA/Megatron-LM/blob/main/tools/merge_datasets.py) to merge the `bin/idx` files into a single file
    * Option C: Preprocess each `.jsonl` file separately and just pass the multiple `bin/idx` to Megatrons [`BlendedDataset`](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/apidocs/core/core.datasets.blended_dataset.html#module-core.datasets.blended_dataset) without merging them beforehand
