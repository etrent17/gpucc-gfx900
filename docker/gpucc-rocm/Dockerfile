ARG ROCM_IMAGE
FROM ${ROCM_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive

# Common toolchain for the GPUCC HIP build. Project-specific packages discovered
# from the checkout's README/Makefiles should be added to this list as needed.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    binutils \
    ca-certificates \
    clang \
    cmake \
    file \
    gdb \
    git \
    make \
    ninja-build \
    pkg-config \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /work
CMD ["bash"]
