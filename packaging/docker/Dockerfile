# EraLLM 0-GPU OCI image (`erallm check`, `--backend mock`, OpenAI HTTP server).
# Build: docker build -f packaging/docker/Dockerfile -t erallm:check .
FROM rust:1.98.1-bookworm AS builder

WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY format/rust format/rust
COPY runtime runtime

RUN cargo build --locked --release --bin erallm \
    && strip target/release/erallm

FROM debian:bookworm-slim AS runtime

LABEL org.opencontainers.image.title="EraLLM" \
      org.opencontainers.image.description="Native Rust runtime for erallm-checkpoint v1 Checkpoints (0-GPU check & mock image)" \
      org.opencontainers.image.source="https://github.com/erallm/erallm" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 --shell /usr/sbin/nologin erallm

COPY --from=builder /src/target/release/erallm /usr/local/bin/erallm
COPY LICENSE THIRD_PARTY_NOTICES.md /usr/share/licenses/erallm/

USER erallm
WORKDIR /home/erallm
EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/erallm"]
CMD ["--help"]
