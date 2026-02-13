# Cluster Benchmarking

## Storage

- Validate storage performance and GPUDirect storage configuration via the following steps ([source](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html)):
- Check GPUDirect storage configuration:
  - `/usr/local/cuda/gds/tools/gdscheck.py -p`
- Verify GPUDirect storage:
  - `/usr/local/cuda-x.y/gds/tools/gds_verify -f </disk_path/some_gds_test.dat> -d 0 -o 0 -s 1G -n 1 -m 1`
- Benchmark GPUDirect storage via `gdsio` or `/usr/local/cuda-x.y/tools/gdsio`:
  - Command from Huggingface:
    - `gdsio -f </disk_path/some_gds_test.dat> -d 0 -w <n_threads> -s 10G -i <io_size> -I 1 -x 1 -T 10`
  - Storage –> GPU Memory:
    - `gdsio -f </disk_path/some_gds_test.dat> -d 0 -w <n_threads> -s 10G -i <io_size> -I 0 -x 0`
  - Storage –> CPU Memory:
    - `gdsio -f </disk_path/some_gds_test.dat> -d 0 -w <n_threads> -s 10G -i <io_size> -I 0 -x 1`
  - Storage –> CPU Memory –> GPU Memory:
    - `gdsio -f </disk_path/some_gds_test.dat> -d 0 -w <n_threads> -s 10G -i <io_size> -I 0 -x 2`
  - Goal: See IOPS and bandwidth for different I/O sizes (small I/O sizes (64k to 256k) vs large I/O sizes (2M to 8M)) and thread counts


## GPUs

- Validate GPUs via [DCGM Diagnostics](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/dcgm-diagnostics.html)
  - `dcgmi diag -r 4 -v -d VERB`
- Heat test GPUs via [GPU fryer](https://github.com/huggingface/gpu-fryer)
  - E.g. `docker run --gpus all ghcr.io/huggingface/gpu-fryer:1.1.0 600` on each node
- Compute stress test GPUs via [gpu-burn](https://github.com/wilicc/gpu-burn)
  - E.g. `gpu_burn -d 3600` on each node

## Network

- NCCL tests for multi-GPU communication:
  - `"/opt/nccl-tests/build/${TEST_NAME} -b 8 -e 8G -f 2 -g 1 -d float` on all nodes at once, where `TEST_NAME` is one of `all_reduce_perf`, `all_gather_perf`, `broadcast_perf`, `reduce_perf`, `reduce_scatter_perf`, or `sendrecv_perf`.
  - Example with Singularity container (from Nvidia's Nemo Image) to be run in Slurm script:
    ```bash
    CONTAINER_IMAGE="/path/to/nvidia/nemo/image.sif"
    LOG_DIR="/path/to/log/directory"

    TEST_NAME="all_reduce_perf"
    TEST_CMD="/opt/nccl-tests/build/${TEST_NAME}" 
    TEST_ARGS="-b 8 -e 8G -f 2 -g 1 -d float"
    
    NCCL_LOG_DIR="${LOG_DIR}/nccl_tests/container/${SLURM_NNODES}N_job${SLURM_JOB_ID}"
    mkdir -p "${NCCL_LOG_DIR}"
    
    # We use 'srun' here with the default allocation (all tasks)
    # This runs the test on ALL allocated ranks.
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ENV,GRAPH srun \
        --time=00:10:00 \
        --output="${NCCL_LOG_DIR}/${TEST_NAME}.out" \
        --error="${NCCL_LOG_DIR}/${TEST_NAME}.err" \
        --mpi=pmix_v3 \
        --cpu-bind=cores \
        singularity exec --nv \
        "${CONTAINER_IMAGE}" ${TEST_CMD} ${TEST_ARGS}
    ```
- Inner node bandwidth measurements using [nvbandwidth](https://github.com/NVIDIA/nvbandwidth):
  - E.g. `./nvbandwidth -t host_to_device_memcpy_ce -b <message_size> -i 5`

## Scaling Tests

### [Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)

- The goal is to test the scaling of distributed training across multiple nodes and GPUs, and to identify any bottlenecks in the communication or computation.
- Run the `Megatron-Bridge` tests with different configurations in particular different architectures (MoE and dense) and acquire values for the following metrics:
  - Training throughput (samples/sec)
  - GPU utilization/ MFU (%)
  - Communication overhead (time spent in communication vs computation)
  - Memory usage (GPU memory and CPU memory)
- Interesting archtitectures to test:
  - [Nemotron 3 Nano](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/llm/nemotron3.html)
  - [Qwen2.5 72B](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/llm/qwen.html)

### [Modalities](https://github.com/Modalities/modalities)

- Similar to the `Megatron-Bridge` tests, the goal is to test the scaling of distributed training across multiple nodes and GPUs, and to identify any bottlenecks in the communication or computation.

## Additional Source

- https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook
