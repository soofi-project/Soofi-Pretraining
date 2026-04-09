#!/bin/bash
#SBATCH --job-name=nccl-allreduce-64-nodes
#SBATCH --partition=all
#SBATCH --qos=critical
#SBATCH --nodes=64
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=27
#SBATCH --gpus-per-node=8
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/data/results/nccl_test_logs/%x-%j.out.log
#SBATCH --error=/data/results/nccl_test_logs/%x-%j.err.log
##SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24],dgx-3nb-08-34,dgx-3nb-09-[04,14],dgx-3nb-14-[14,24,34],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24],dgx-3nb-06-[04,14,24,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,24],dgx-3nb-09-[24,34],dgx-3nb-14-04,dgx-3nb-17-34,dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nd-17-04
##SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],dgx-3nb-06-[04,14,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,24,34],dgx-3nb-09-[04,14,24,34],dgx-3nb-14-[04,14,24,34],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nd-17-04
##SBATCH --nodelist=dgx-3nb-02-[04,14,24,34],dgx-3nb-03-[04,14,24,34],dgx-3nb-04-[04,14,24,34],dgx-3nb-05-[04,14,24,34],dgx-3nb-06-[04,14,34],dgx-3nb-07-[04,14,24,34],dgx-3nb-08-[04,14,24,34],dgx-3nb-09-[04,14,24,34],dgx-3nb-14-[04,14,24,34],dgx-3nb-15-[04,14,24,34],dgx-3nb-16-[04,14,24,34],dgx-3nb-17-[04,14,24,34],dgx-3nb-18-[04,14,24,34],dgx-3nb-19-[04,14,24,34],dgx-3nb-20-[04,14,24,34],dgx-3nb-21-[04,14,24,34],dgx-3nd-17-04
#SBATCH --exclusive
##SBATCH --exclude=dgx-3nb-08-14,dgx-3nb-09-34,dgx-3nb-14-04
#SBATCH --exclude=dgx-3nc-04-24,dgx-3nd-02-[04,14,24,34],dgx-3nd-03-[04,14,24,34],dgx-3nd-04-[04,14,24,34],dgx-3nd-05-[04,14,24,34],dgx-3nd-06-[04,14,24,34],dgx-3nd-07-[04,14,24,34],dgx-3nd-08-[04,14,24,34],dgx-3nd-09-[04,14,24,34],dgx-3nd-14-[04,14,24,34],dgx-3nd-15-[04,14,24,34],dgx-3nd-16-[04,14,24,34],dgx-3nd-17-[14,24,34],dgx-3nd-18-[04,14,24,34],dgx-3nd-19-[04,14,24,34],dgx-3nd-20-[04,14,24,34],dgx-3nd-21-[04,14,24,34]

set -Eeuxo pipefail
date
sinfo
script_path="$(cd -- "$(dirname -- "$0")" && pwd -P)/$(basename -- "$0")"
cat "$script_path"
env | grep SLURM
echo "Script parameters: $@"

######################################################
# begin environment variables
######################################################
# export NCCL_ALGO=Ring
##export NCCL_PXN_DISABLE=1

  # --- NVIDIA / Mellanox ---
export MELLANOX_VISIBLE_DEVICES="all"
export CUDA_DEVICE_ORDER="PCI_BUS_ID"
  # --- UCX ---
export UCX_TLS="rc"
export UCX_NET_DEVICES="mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1"
  # --- NCCL ---
export NCCL_IB_HCA="=mlx5_4,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_13,mlx5_14,mlx5_15"
export NCCL_SOCKET_IFNAME="bond0"
export NCCL_NVLS_ENABLE="0"
export NCCL_P2P_LEVEL="NVL"
export NCCL_MIN_CTAS="16" ###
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
export CUDA_DEVICE_MAX_CONNECTIONS=32 #(up from 1 if deepep/hybridep are used, else 8) was 32!
export NVTE_FWD_LAYERNORM_SM_MARGIN=20
export NVTE_BWD_LAYERNORM_SM_MARGIN=20
export NVLINK_DOMAIN_SIZE=8
export USE_MNNVL=0
export NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN=8


# New ones
export NCCL_IB_QPS_PER_CONNECTION=8
export NCCL_IB_SPLIT_DATA_ON_QPS=0
#Change those cvariables if the the RDMA intrefaces have different names!!!!!
export NCCL_IB_HCA=mlx5_4,mlx5_7,mlx5_8,mlx5_9,mlx5_10,mlx5_13,mlx5_14,mlx5_15
export UCX_NET_DEVICES="mlx5_4:1,mlx5_7:1,mlx5_8:1,mlx5_9:1,mlx5_10:1,mlx5_13:1,mlx5_14:1,mlx5_15:1"
export PMIX_MCA_gds=hash
export MCA_btl_tcp_if_include=bond0
export MCA_oob_tcp_if_include=bond0
export NVTE_UB_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_btl_openib_warn_default_gid_prefix=0
export OMPI_MCA_coll_hcoll_enable=0
export NCCL_NVLS_ENABLE=0
export NCCL_P2P_LEVEL=NVL
export NCCL_MIN_CTAS=16
export SLURM_CPU_BIND=none
export NCCL_DEBUG=info
export NCCL_SHARP_DISABLE=1

######################################################
# end environment variables
######################################################

# NCCL_CONTAINER_IMAGE="/data/enroot/images/hpc-benchmarks-25.04.sqsh"
NCCL_CONTAINER_IMAGE="/data/enroot/images/hpc-benchmarks-25.09.sqsh"
# NCCL_CONTAINER_IMAGE="/data/enroot/images/hpc-benchmarks-26.02.sqsh"

# Debug
export NCCL_DEBUG=WARN
# export NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH,NET

env | grep -i nccl

echo "Job started at $(date)"
echo "Running on nodes: $SLURM_NODELIST"

# Run NCCL all_reduce test with container

##srun --mpi=pmix \
##    --container-image=${NCCL_CONTAINER_IMAGE} \
##    sh -c 'numactl --cpunodebind=$((SLURM_LOCALID/4)) --membind=$((SLURM_LOCALID/4)) all_reduce_perf_mpi -b 8 -f 2 -g 1 -e 16GB --iters 100'
### was 25.09
for i in `seq 1 5`; do
srun --mpi=pmix \
    --container-image=${NCCL_CONTAINER_IMAGE} \
    bash -c "\
      numactl --cpunodebind=\$((SLURM_LOCALID/4)) --membind=\$((SLURM_LOCALID/4)) \
      all_reduce_perf_mpi -b 8 -f 2 -g 1 -e 16GB --iters 100 \
    "
    sleep 2
done

echo "Job finished at $(date)"
