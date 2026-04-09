#!/bin/bash
#SBATCH -p dev
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=27
#SBATCH --gpus-per-node=8
#SBATCH -N 1

if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
    cat <<'EOF'
Usage:
  sbatch -p all --qos=critical -N X -w nodelist --time=00:30:00 /home/david.fitzek/repos/SoofiTraining/hpc-tests/hpl/hpl_test.sbatch

Description:
  Submit the HPL benchmark as a Slurm batch job. The script requests one node
  and eight GPUs by default, but Slurm options like node count, nodelist, and
  wall time can be overridden at submission time.

Example:
  sbatch -p all --qos=critical -N 1 -w dgx-3nb-06-24 --time=00:30:00 /home/david.fitzek/repos/SoofiTraining/hpc-tests/hpl/hpl_test.sbatch
EOF
    exit 0
fi

mount|grep /home &>/dev/null || mount /home
module load slurm
timeout 100 bash /home/cmsupport/workspace/sysinfo.sh 2>&1

topdir=/home/cmsupport/workspace

source ${topdir}/hpcx-v2.25.1-gcc-doca_ofed-ubuntu24.04-cuda13-x86_64/hpcx-mt-init-ompi.sh
hpcx_load
source ${topdir}/cuda/env.sh
export HPL_HOME=${topdir}/nvidia_hpc_benchmarks_openmpi-linux-x86_64-25.09.06-archive/cuda13

echo
echo "NODELIST=$SLURM_JOB_NODELIST"
hosts=($(scontrol show hostname $SLURM_JOB_NODELIST))

export PDSH_SSH_ARGS_APPEND="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=quiet -o CheckHostIP=no -o PreferredAuthentications=publickey"
echo "INFO: Doing clean work"
pdsh -R ssh -w ${SLURM_JOB_NODELIST} <<- '_E_'|dshbak -c
pkill -9 xhpl || true
echo 3 > /proc/sys/vm/drop_caches
for i in $(grep ACTIVE /sys/class/infiniband/*/ports/1/state|cut -f5 -d'/'); do mlxlink -d ${i} -p 1 --pc &>/dev/null; done
_E_
echo "INFO: Clean work done"

ew_nics=(mlx5_4 mlx5_7 mlx5_8 mlx5_9 mlx5_10 mlx5_13 mlx5_14 mlx5_15)
eth_nic=bond0

export MELLANOX_VISIBLE_DEVICES=all
export PMIX_MCA_gds=hash
export UCX_TLS=rc
export UCX_NET_DEVICES="$(echo ${ew_nics[@]}|tr ' ' '\n'|xargs -I {} echo {}:1|paste -s -d',')"
export NCCL_IB_HCA="=$(echo ${ew_nics[@]}|tr ' ' '\n'|xargs -I {} echo {}|paste -s -d',')"
export NVSHMEM_HCA_LIST="$(echo ${ew_nics[@]}|tr ' ' '\n'|xargs -I {} echo {}:1|paste -s -d',')"
export NCCL_SOCKET_IFNAME=${eth_nic}
export MCA_btl_tcp_if_include=${eth_nic}
export MCA_oob_tcp_if_include=${eth_nic}
#export NVTE_UB_SOCKET_IFNAME=${eth_nic}
#export GLOO_SOCKET_IFNAME=${eth_nic}
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_btl_openib_warn_default_gid_prefix=0
export OMPI_MCA_coll_hcoll_enable=0
#export NCCL_IB_GID_INDEX=3
#export NCCL_IB_TC=96
#export NCCL_IB_TC=96
#export NCCL_IB_GID_INDEX=3
export NCCL_IB_ADAPTIVE_ROUTING=1
export NCCL_IB_SL=1
export NCCL_IB_QPS_PER_CONNECTION=4
export NCCL_MIN_NCHANNELS=32
export NCCL_NVLS_ENABLE=0
export NCCL_P2P_LEVEL=NVL
export NCCL_MIN_CTAS=16
export SLURM_CPU_BIND=none
export NCCL_DEBUG=INFO
#
export HPL_OOC_MODE=0
export HPL_USE_NVSHMEM=1
export HPL_P2P_AS_BCAST=4 #(0->ncclBcast, 1->ncclSend / Recv, 2->CUDA - aware MPI, 3->host MPI, 4->NVSHMEM)
export HPL_TEST_SYSTEM=0
export HPL_CUSOLVER_MP_TESTS=0
export HPL_EMULATE_DOUBLE_PRECISION=1
export HPL_DOUBLE_PRECISION_EMULATION_MANTISSA_BIT_COUNT=53
export MONITOR_GPU=1
export NVSHMEM_DISABLE_NVLS=1
export NVSHMEM_ENABLE_NIC_PE_MAPPING=1
export NVSHMEM_DISABLE_GDRCOPY=1
export CUDA_MODULE_LOADING=EAGER
#
source ${HPL_HOME}/hpc-benchmarks-gpu-env.sh
set -x
ldd ${HPL_HOME}/hpl-linux-x86_64/xhpl
srun --export=ALL --cpu-bind=none --mpi=pmix \
  bash -lc 'echo "RANK=${SLURM_PROCID} LOCAL_RANK=${SLURM_LOCALID} HOST=$(hostname)"; grep Cpus_allowed_list /proc/self/status; taskset -cp $$'
srun --export=ALL --cpu-bind=none --mpi=pmix \
  bash ${HPL_HOME}/hpl-linux-x86_64/hpl.sh \
    --gpu-affinity 0:1:2:3:4:5:6:7 \
    --mem-affinity 0:0:0:0:1:1:1:1 \
    --dat /home/cmsupport/workspace/hpl/hpldat/HPL-B200-${#hosts[*]}N.dat
set +x

pdsh -R ssh -f 64 -w $SLURM_JOB_NODELIST <<- 'EOF' | dshbak -c
for i in mlx5_{4,7,8,9,10,13,14}; do echo $i $(cat /sys/class/infiniband/${i}/ports/1/{link_layer,phys_state,state}|awk '{print $NF}'|paste - - -) LINK_DOWNED=$(</sys/class/infiniband/${i}/ports/1/counters/link_downed); done
EOF
