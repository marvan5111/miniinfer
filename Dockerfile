# Builds miniinfer and bakes a small chat model into the image. Works on any Docker host (Hugging Face Spaces, Fly.io,
# Render, a VPS). Build:   docker build -t miniinfer .      Run:   docker run -p 8080:8080 miniinfer
#
# The build uses a generic x86-64 target instead of the .cargo/config.toml setting `target-cpu=native`, because the
# machine that builds the image is not the machine that runs it. The hand-written AVX2 int8 kernel is chosen at run
# time, so int8 decoding still uses it where the CPU has AVX2.

FROM rust:1-bookworm AS build
WORKDIR /src
COPY . .
ENV RUSTFLAGS="-C target-cpu=x86-64"
RUN cargo build --release && cp target/release/miniinfer /miniinfer

FROM debian:bookworm-slim AS model
ARG MODEL_REPO=HuggingFaceTB/SmolLM2-135M-Instruct
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN mkdir /model && cd /model && for f in config.json model.safetensors tokenizer.json tokenizer_config.json generation_config.json; do \
      curl -L -f -sS -O https://huggingface.co/${MODEL_REPO}/resolve/main/$f; done

FROM debian:bookworm-slim
LABEL org.opencontainers.image.source="https://github.com/marvan5111/miniinfer"
# Hugging Face Spaces runs containers as user 1000.
RUN useradd -m -u 1000 user
COPY --from=build /miniinfer /usr/local/bin/miniinfer
COPY --from=model --chown=user /model /home/user/model
USER user
# Worker threads for the matrix products. Set this to the number of CPU cores of the host.
ENV MINIINFER_THREADS=2
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "miniinfer serve --model /home/user/model --addr 0.0.0.0:${PORT} --quant q8 --ctx 1024 --max-in-flight 6 --max-reply-tokens 300 --model-name SmolLM2-135M-Instruct"]
