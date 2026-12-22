# Clean-room Ubuntu 24.04 container for building and running the Verbatim artifact.
# Build from the artifact root directory:
#   docker build -f docker/Dockerfile -t verbatim-artifact .
# Run the offline kick-the-tyres suite (no network access required at run time):
#   docker run --rm --network=none verbatim-artifact
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/opt/rustup \
    CARGO_HOME=/opt/cargo \
    PATH=/opt/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        pkg-config \
        python3 \
        time \
    && rm -rf /var/lib/apt/lists/*

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.99.1 \
    && rustc --version \
    && cargo --version

RUN useradd -M -d /workspace -s /bin/bash evaluator \
    && mkdir -p /workspace \
    && chown -R evaluator:evaluator /workspace /opt/rustup /opt/cargo

WORKDIR /workspace

COPY --chown=evaluator:evaluator README.md ARTIFACT.md LICENSE rust-toolchain.toml ./
COPY --chown=evaluator:evaluator flock/ flock/
COPY --chown=evaluator:evaluator jpeg-ref/ jpeg-ref/
COPY --chown=evaluator:evaluator circuits-entropy/ circuits-entropy/
COPY --chown=evaluator:evaluator circuits-pixel/ circuits-pixel/
COPY --chown=evaluator:evaluator verbatim/ verbatim/
COPY --chown=evaluator:evaluator corpus/ corpus/
COPY --chown=evaluator:evaluator reference-results/ reference-results/
COPY --chown=evaluator:evaluator scripts/ scripts/

USER evaluator

ARG CARGO_BUILD_JOBS=4
ARG RUSTFLAGS=""

RUN cd verbatim && \
    if [ -n "${RUSTFLAGS}" ]; then \
        RUSTFLAGS="${RUSTFLAGS}" cargo build --release --locked -j "${CARGO_BUILD_JOBS}" \
            -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
            -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic; \
    else \
        cargo build --release --locked -j "${CARGO_BUILD_JOBS}" \
            -p verbatim-jpeg --example prove-edit --example prove-crop --example verify-edit \
            -p verbatim-c2pa --bin extract-claim --bin verify-claim --bin verify-provenance --example gen-synthetic; \
    fi

CMD ["bash", "scripts/artifact/quick.sh", "--skip-build", "--threads", "4"]
