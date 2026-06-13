# Gym Face Recognition API

FastAPI backend for local face embedding, member enrollment, and kiosk check-in.
Postgres stores member/check-in metadata. Qdrant stores face vectors.

## Setup

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

InsightFace downloads its configured model pack into `models/` on first startup. The default pack is `buffalo_l`.
Run Postgres and Qdrant before starting the backend locally, or use Docker Compose from the project root.

## Run

```bash
. .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

The backend stores embedding metadata and check-in metadata only; it does not persist uploaded face images.

## Docker

From the project root:

```bash
docker compose up --build backend
```

The compose service mounts `detector-server/models` into the container so the InsightFace model persists across restarts.
Compose also starts `postgres:16-alpine` and Qdrant with named volumes for metadata and vector persistence.

## Configuration

- `MATCH_THRESHOLD`: cosine threshold, default `0.45`
- `CHECKIN_COOLDOWN_SECONDS`: duplicate accepted check-in window, default `30`
- `INSIGHTFACE_MODEL_NAME`: default `buffalo_l`
- `INSIGHTFACE_MODEL_ROOT`: default `./models`
- `DATABASE_URL`: default `postgresql://gym:gym@localhost:5432/gym_faces`
- `QDRANT_URL`: default `http://localhost:6333`
- `QDRANT_COLLECTION`: default `gym_face_embeddings`
- `CORS_ORIGINS`: comma-separated origins, default local Next.js dev URLs
