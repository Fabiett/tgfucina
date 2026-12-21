# Multi-stage hardened build for tgfucina (Podman / OCI compatible)
# Stage 1: Build release binary with dependency layer caching
FROM docker.io/library/rust:1-bookworm AS builder

WORKDIR /build

# Cache dependencies first
COPY Cargo.toml Cargo.lock* ./
RUN mkdir -p src migrations \
    && echo 'fn main() {}' > src/main.rs \
    && echo '' > src/lib.rs \
    && cargo build --release \
    && rm -rf src

# Build actual application
COPY migrations ./migrations
COPY src ./src
RUN touch src/main.rs src/lib.rs && cargo build --release --bin tgfucina

# Stage 2: Minimal non-root runtime image (UID/GID 1000 for hardened Podman Quadlets)
FROM docker.io/library/debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 tgfucina \
    && useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin tgfucina \
    && mkdir -p /data \
    && chown 1000:1000 /data

COPY --from=builder /build/target/release/tgfucina /usr/local/bin/tgfucina

USER 1000:1000
WORKDIR /home/tgfucina

ENV DATABASE_URL=sqlite:///data/tgfucina.db?mode=rwc \
    TG_SESSION_PATH=/data/tgfucina.session \
    DASHBOARD_BIND=0.0.0.0:8080 \
    LOG_FORMAT=json \
    RUST_LOG=tgfucina=info,grammers=warn

EXPOSE 8080
VOLUME ["/data"]

ENTRYPOINT ["/usr/local/bin/tgfucina"]
