# frontTP

React frontend for `testProjects` FastAPI backend.

## Features

- Backend health dashboard (`/health`) with LLM/vector status
- Document ingest form (`/ingest`) with file + metadata
- Query panel (`/query`) with answer, claims, contradictions, and raw JSON
- Responsive UI with cards, status badges, and scrollable result sections

## Run

```bash
cd /home/rabdel/projects/frontTP
rm -rf node_modules package-lock.json
npm install
npm run dev
```

Frontend runs on `http://localhost:5173`.

Backend expected on `http://localhost:8080`.
Vite proxy forwards `/health`, `/ingest`, `/query` requests to backend.

## Optional env

Create `.env` in `frontTP` if you want direct API URL instead of proxy:

```bash
VITE_API_BASE_URL=http://localhost:8080
```

## Production build

```bash
npm run build
npm run preview
```
