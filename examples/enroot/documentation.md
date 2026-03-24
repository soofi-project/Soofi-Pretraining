# Training Llama 3 8B with Modalities

## Relevant files

- Data file: data/fineweb_sample-10BT.pbin
- Enroot image: nemo-custom+modalities.sqsh
- Run script for local run on single 8 GPU node: run_modalities_local_enroot.sh
- Run script for SLURM job: run_modalities_slurm_enroot.sh
- Modalities training config: llama3_8b_fsdp.yaml

## Steps to run

- Create container: `enroot create --name nemo-custom+modalities nemo-custom+modalities.sqsh`
- Either run locally: `bash run_modalities_local_enroot.sh`
- Or adapt SLURM file and run on cluster: `sbatch run_modalities_slurm_enroot.sh`


# Training Nemotron 3 Nano with Megatron Bridge

## Relevant files

- Enroot image: nemo-custom.sqsh
- Additional enroot image based on the unmodified nemo image: nvcr.io+nvidia+nemo+25.11.nemotron_3_nano.sqsh
- Run script for local run on single 8 GPU node: run_bridge_local_enroot_nemotron_3.sh
- Run script for SLURM job: run_bridge_slurm_enroot_nemotron_3.sh
- Nemotron 3 Nano training config: nemotron_3_recipe.py
- NOTE: With the given config, a dummy file included in Megatron Bridge is being used.
  - However, an alternative data file is included in data/train_text_document.bin and data/train_text_document.idx.

## Steps to run

- Create container: `enroot create --name nemo-custom nemo-custom.sqsh`
- Either run locally: `bash run_bridge_local_enroot_nemotron_3.sh`
- Or adapt SLURM file and run on cluster: `sbatch run_bridge_slurm_enroot_nemotron_3.sh`

## Additional experiments

- Run with unmodified nemo container
  - Create container: `enroot create --name nemo-base nvcr.io+nvidia+nemo+25.11.nemotron_3_nano.sqsh`
  - In SLURM script, change ENROOT_CONTAINER_NAME to "nemo-base".
  - In SLURM script, set ENABLE_NCCL_TESTS to false.
- Compare setting `enable_deepep` in nemotron_3_recipe.py to True and false
