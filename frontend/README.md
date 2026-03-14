# RAG System Frontend

Minimal React dashboard for interacting with the FastAPI backend.

## Backend setup

```bash
cd <project-root>
uv run python -m src.rag_system.api
# http://localhost:8000
```

## Frontend setup

```bash
cd frontend
npm install
npm run dev
# http://localhost:5173
```

## Notes

- API base URL defaults to `http://localhost:8000`.
- Override with `VITE_API_BASE` if needed.
