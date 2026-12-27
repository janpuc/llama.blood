# Multi-stage Vulkan build for llama.blood (AMD RADV / Intel ANV / NVIDIA / Lavapipe).
# Exposes /usr/local/bin/llama-server as a drop-in container for llmkube.

FROM ubuntu:24.04 AS builder

ARG DEBIAN_FRONTEND=noninteractive
ARG BLOOD_VERSION=0.0.22
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git clang lld glslang-tools python3 \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/blood /out && \
    curl -fsSL "https://github.com/anomalyco/blood/releases/download/v${BLOOD_VERSION}/blood-${BLOOD_VERSION}-linux-x86_64.tar.gz" \
      | tar -xzf - -C /opt/blood && \
    ln -s /opt/blood/blood /usr/local/bin/blood

WORKDIR /src
COPY . .

RUN bash tools/build_vulkan.sh && \
    blood pkg fetch && \
    blood build bcpp.main --release -o /out/blood_cpp && \
    blood build llama_blood_server.main --release -o /out/llama-server

FROM ubuntu:24.04 AS runtime

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /out/blood_cpp /usr/local/bin/blood_cpp
COPY --from=builder /out/llama-server /usr/local/bin/llama-server

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/llama-server"]
