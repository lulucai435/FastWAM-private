FROM nvidia/cuda:12.8.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics FW_HOME=/work
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl ca-certificates python3 python3-venv build-essential ffmpeg \
    libgl1 libegl1 libglvnd0 libvulkan1 vulkan-tools libx11-6 libxext6 libxrender1 \
    libxrandr2 libxi6 libxinerama1 libxcursor1 libsm6 libglib2.0-0 libgomp1 \
    libglu1-mesa libusb-1.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /repo
ENTRYPOINT ["bash", "/repo/setup/skill_budget/setup.sh"]
