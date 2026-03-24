#!/bin/bash

enroot start \
    --rw \
    --mount /raid/s3/opengptx/max_lue/repositories/modalities-benchmarking/assets/modalities/data/soofi:/data:none:bind,ro \
    --mount ./llama3_8b_fsdp.yaml:/workspace/llama3_8b_fsdp.yaml:none:bind,ro,x-create=file \
    --mount ./output:/results \
    --env MASTER_ADDR=127.0.0.1 \
    --env MASTER_PORT=29514 \
    nemo-custom+modalities \
    bash -lc '\
        python -m torch.distributed.run \
            --nproc_per_node=8 \
            --rdzv_endpoint=${MASTER_ADDR}:${MASTER_PORT} \
            --nnodes=1 \
            --node_rank=0 \
            --rdzv_backend=c10d \
            /opt/modalities/src/modalities/__main__.py run \
                --config_file_path /workspace/llama3_8b_fsdp.yaml \
                --experiments_root_path /results \
        '
    || echo "Training failed, check logs"
