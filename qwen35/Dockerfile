FROM debian:trixie-slim@sha256:8aa5a7bf5a1955bddbe7d74fcdd0b91ab30e74362a8b73af672b0481b35b44a0 AS base
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers && rm -rf /var/lib/apt/lists/*

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev make libvulkan-dev glslc
WORKDIR /src
COPY Makefile ds4.c ds4_vulkan.c *.h *.inc ./
COPY vulkan/ ./vulkan/
COPY qwen35/ ./qwen35/
RUN make VULKAN=1 -j3 ds4-qwen35

FROM base
WORKDIR /app
COPY --from=build /src/ds4-qwen35 ./
COPY --from=build /src/vulkan/qwen35*.spv /src/vulkan/qwen_gdn.spv ./vulkan/
COPY LICENSE ./
USER 1000:1000
ENTRYPOINT ["/app/ds4-qwen35"]
