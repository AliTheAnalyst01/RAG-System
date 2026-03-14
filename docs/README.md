# RAG System

Retrieval-Augmented Generation (RAG) system for answering questions using a hybrid
retriever (BM25 + dense vectors), optional cross-encoder reranking, and an LLM
for response generation. The stack includes Weaviate for vector storage, Redis
for caching, and Prometheus/Grafana for monitoring.

The API exposes a single `/query` endpoint for retrieval and generation, plus
health and metrics endpoints for operational visibility. The project is designed
to run locally with Docker Compose and scale to larger corpora with minimal
architecture changes.

## Prerequisites

- Docker and Docker Compose
- Python 3.10+ (for local development)
- UV package manager (`uv`)

## Installation

This project uses [UV](https://github.com/astral-sh/uv) as the package manager.

```bash
uv sync

source .venv/bin/activate  # On Linux/Mac
# or
.venv\Scripts\activate  # On Windows
```

## Configuration

Copy `.env.example` to `.env` and set your keys and service URLs.

```bash
cp .env.example .env
```

Key environment variables:

- `GEMINI_API_KEY`: Gemini API key for LLM generation
- `REDIS_URL`: Redis connection URL
- `WEAVIATE_URL`: Weaviate instance URL

## Running with docker-compose

```bash
docker compose up -d
docker compose ps
```

Services and ports:

- API: `http://localhost:8000`
- Weaviate: `http://localhost:8080`
- Redis: `localhost:6380`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3001`

## Example API calls

Health check:

```bash
curl -s http://localhost:8000/health
```

Query the system:

```bash
curl -s http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is Retrieval-Augmented Generation?",
    "top_k": 5,
    "enable_reranking": true,
    "timeout": 30
  }'
```

Metrics:

```bash
curl -s http://localhost:8000/metrics | head -20
```

System stats:

```bash
curl -s http://localhost:8000/stats
```

## Project Structure

```
.
├── config/                   # Configuration files
├── data/                     # Data, evaluation outputs
├── monitoring/               # Prometheus/Grafana configs
├── scripts/                  # Utilities and evaluation scripts
├── src/
│   └── rag_system/           # Core RAG modules
├── tests/                    # Tests and synthetic documents
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```

## License

MIT
