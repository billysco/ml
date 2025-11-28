# Multi-stage build for Rust backend

# Build stage
FROM rust:1.80 as builder

WORKDIR /app

# Copy manifests
COPY Cargo.toml Cargo.toml
COPY domain domain
COPY jobs jobs
COPY core-ml core-ml
COPY backend-api backend-api

# Build for release
RUN cargo build --release --bin backend-api

# Runtime stage
FROM debian:bookworm-slim

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    ca-certificates \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy binary from builder
COPY --from=builder /app/target/release/backend-api /app/backend-api

# Create directories for artifacts and cache
RUN mkdir -p /app/artifacts /app/models_cache

# Expose port
EXPOSE 3000

# Set environment variables
ENV HOST=0.0.0.0
ENV PORT=3000
ENV ARTIFACTS_DIR=/app/artifacts
ENV MODELS_CACHE_DIR=/app/models_cache

# Run the binary
CMD ["/app/backend-api"]

