#!/bin/bash
#SBATCH --job-name=nccl-allreduce
#SBATCH --partition=all
#SBATCH --qos=critical
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=8
# SBATCH --cpus-per-task=28
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out.log
# SBATCH --error=logs/%x-%j.err.log

sinfo

######################################################
# begin environment variables
######################################################

# --- NVIDIA / Mellanox ---
export MELLANOX_VISIBLE_DEVICES="all"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
# --- UCX ---
export UCX_TLS="rc"
export UCX_NET_DEVICES="mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1"
# --- NCCL ---
export NCCL_IB_HCA="=mlx5_4,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_13,mlx5_14,mlx5_15"
export NCCL_SOCKET_IFNAME="bond0"
export NCCL_NVLS_ENABLE="1"
export NCCL_P2P_LEVEL="NVL"
export NCCL_MIN_CTAS="16"
# --- MPI / PMIx ---
export PMIX_MCA_gds="hash"
export OMPI_ALLOW_RUN_AS_ROOT="1"
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1"
export OMPI_MCA_btl_openib_warn_default_gid_prefix="0"
export OMPI_MCA_coll_hcoll_enable="0"
export MCA_btl_tcp_if_include="bond0"
export MCA_oob_tcp_if_include="bond0"
# --- NVTransformer Engine ---
export NVTE_UB_SOCKET_IFNAME="bond0"
# --- Gloo ---
export GLOO_SOCKET_IFNAME="bond0"
# --- Slurm ---
export SLURM_CPU_BIND="none"
# environment variables for telekom cluster (from Nvidia)
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TOKENIZERS_PARALLELISM=False
export TORCH_NCCL_HIGH_PRIORITY=1
export CUDA_DEVICE_MAX_CONNECTIONS=32 #(up from 1 if deepep/hybridep are used, else 8)
export NVTE_FWD_LAYERNORM_SM_MARGIN=20
export NVTE_BWD_LAYERNORM_SM_MARGIN=20
export NVLINK_DOMAIN_SIZE=8
export USE_MNNVL=0
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8

######################################################
# end environment variables
######################################################


# Debug
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH

echo "Job started at $(date)"
echo "Running on nodes: $SLURM_NODELIST"

# Run NCCL all_reduce test with container

srun --mpi=pmix \
     --container-image=/data/enroot/images/hpc-benchmarks-25.09.sqsh \
     all_reduce_perf_mpi -b 8 -f 2 -g 1 -e 16GB

echo "Job finished at $(date)"