# Multi-stage Dockerfile for RAG System
# Stage 1: Builder stage - install dependencies and build the application
FROM python:3.11-slim-bookworm AS builder

# Set build arguments
ARG UV_VERSION=0.5.3

# Install system dependencies required for building
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install UV package manager
RUN pip install --no-cache-dir uv==${UV_VERSION}

# Set working directory
WORKDIR /app

# Copy dependency files and source code (this layer will be cached if dependencies don't change)
COPY pyproject.toml ./
COPY docs/README.md ./README.md
COPY src/ ./src/

# Install dependencies using UV
# This creates a virtual environment and installs all dependencies
RUN uv venv /opt/venv
# Install into the virtual environment - uv will use the venv Python from PATH
ENV PATH="/opt/venv/bin:$PATH"
RUN uv pip install .

# Stage 2: Runtime stage - minimal production image
FROM python:3.11-slim-bookworm AS runtime

# Install runtime system dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd -r raguser && useradd -r -g raguser raguser

# Copy virtual environment from builder stage
COPY --from=builder /opt/venv /opt/venv

# Set PATH to use the virtual environment
ENV PATH="/opt/venv/bin:$PATH"

# Set working directory
WORKDIR /app

# Copy application code (this layer will be cached if code doesn't change)
COPY --chown=raguser:raguser src/ ./src/
COPY --chown=raguser:raguser config/ ./config/

# Copy any necessary configuration files
COPY --chown=raguser:raguser docs/README.md ./README.md

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PORT=8000 \
    HOME=/app \
    HF_HOME=/app/.cache/huggingface \
    TRANSFORMERS_CACHE=/app/.cache/huggingface

# Prepare cache directory for non-root user
RUN mkdir -p /app/.cache/huggingface && chown -R raguser:raguser /app

# Switch to non-root user
USER raguser

# Expose the application port
EXPOSE 8000

# Health check using the /health endpoint
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Use uvicorn to run the application
# Graceful shutdown is handled by uvicorn with proper signal handling
CMD ["uvicorn", "rag_system.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
