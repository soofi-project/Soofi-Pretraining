ARG BASE_IMAGE=nvcr.io/nvidia/nemo:26.02.nemotron_3_super
FROM ${BASE_IMAGE}

# ---- Upgrade NCCL version ----
# find a suitable tag here https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/
# ARG NCCL_VERSION=2.29.2-1+cuda13.1
# ENV NCCL_VERSION=${NCCL_VERSION}

# 1. Update package lists
# 2. Unhold existing nccl packages (NVIDIA containers often pin them)
# 3. Install the specific version
# 4. Clean up
# RUN apt-get update && \
#     apt-mark unhold libnccl2 libnccl-dev && \
#     apt-get install -y --no-install-recommends \
#     libnccl2=${NCCL_VERSION} \
#     libnccl-dev=${NCCL_VERSION} && \
#     rm -rf /var/lib/apt/lists/*

# # ---- MPI + nccl-tests ----
# RUN apt-get update && \
#     apt-get install -y --no-install-recommends \
#     build-essential \
#     git \
#     ca-certificates && \
#     rm -rf /var/lib/apt/lists/*

# WORKDIR /opt/nccl-tests
# RUN git clone --depth=1 https://github.com/NVIDIA/nccl-tests.git . && \
#     make -j$(nproc) MPI=1 MPI_HOME=/opt/hpcx/ompi

# # ---- NCCL Inspector ----
# # Build the NCCL Inspector profiler plugin for communication observability
# WORKDIR /opt/nccl-inspector
# RUN git clone --depth=1 https://github.com/NVIDIA/nccl.git . && \
#     cd ext-profiler/inspector && \
#     make -j$(nproc) && \
#     ln -s /opt/nccl-inspector/ext-profiler/inspector/libnccl-profiler-inspector.so /usr/local/lib/

# ENV NCCL_INSPECTOR_LIB=/opt/nccl-inspector/ext-profiler/inspector/libnccl-profiler-inspector.so
