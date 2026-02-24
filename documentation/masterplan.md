# Master plan - what (exactly) to do and when

## Open questions and TODOs

- How to handle checkpoints?
- Trigger alert when SLURM job crashes (use trap?)


## Megatron Bridge

- Move data to target location on cluster (ASAP)
  - ???
- Build enroot images and containers on target infrastructure
  - `docker pull nvcr.io/nvidia/nemo:25.11.nemotron_3_nano`
  - `enroot import dockerd://nvcr.io/nvidia/nemo:25.11.nemotron_3_nano`
  - `enroot create --name nemo-25.11.nemotron_3_nano  nvcr.io+nvidia+nemo+25.11.nemotron_3_nano.sqsh`
  - `enroot start --rw nemo-25.11.nemotron_3_nano bash -lc 'mkdir -p /results && mkdir -p /cache/hf_cache'`
- Adapt paths in SLURM scripts and configs
  - Megatron Bridge SLURM script:
    - data path
    - results path
  - Config:
    - parallelization strategies (if needed)
    - data sets
    - checkpoint loading path for warm starts, test out asap!
- Initialize huggingface cache:
  1. Select cache directory available to all users.
  2. Set access permissions for all users, e.g. `chmod 777 /path/to/cache`.
  3. Set environment variable `HF_HOME=/path/to/cache` in SLURM scripts.
    - Recommendation: Also set in ~/.bashrc of users.
  4. Run a dummy Huggingface script to populate the cache:
    - `python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; AutoTokenizer.from_pretrained('???'); AutoModelForCausalLM.from_pretrained('???')"`
    - Is this the correct reference checkpoint?: [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8)

## Modalities

- Move data to target location on cluster (ASAP)
  - ???
- Build enroot images and containers on target infrastructure
  - `docker build -t nemo-custom:latest -f DockerfileForEnroot .`
  - `docker build -t nemo-custom:modalities -f DockerfileForEnrootWithModalities .`
  - `enroot import dockerd://nemo-custom:modalities`
  - `enroot create --name nemo-custom+modalities nemo-custom+modalities.sqsh`
- Adapt paths in SLURM scripts and configs
  - Modalities SLURM script:
    - data path
    - config file path
    - results path
  - Config:
    - data sets
    - checkpoint loading path for warm starts, test out asap!

## Both

- Switch to different Docker Image for NCCL tests
  - `docker pull nvcr.io/nvidia/hpc-benchmarks:25.09`
  - `enroot import dockerd://nvcr.io/nvidia/hpc-benchmarks:25.09`
  - `enroot create --name hpc-benchmarks nvcr.io+nvidia+hpc-benchmarks+25.09.sqsh`
  - In SLURM scripts, use "hpc-benchmarks" as container for NCCL tests.
- Setup wandb log uploading
- Run [GPU fryer](https://github.com/huggingface/gpu-fryer)
