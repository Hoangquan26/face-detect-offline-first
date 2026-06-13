# Gym Face Detector Demo

Local demo for a gym check-in kiosk:

- Next.js frontend detects faces in-browser with MediaPipe from local assets.
- FastAPI backend creates InsightFace embeddings, persists metadata in Postgres, stores vectors in Qdrant, and returns recognition/check-in decisions.
- Uploaded face images are processed in memory and are not stored by default.

## Backend

```bash
cd detector-server
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The first backend startup downloads InsightFace `buffalo_l` into `detector-server/models/`. Metadata is stored in Postgres and vectors are stored in Qdrant.

Docker alternative:

```bash
docker compose up --build backend
```

## Frontend

```bash
cd detector-client
npm install
npm run sync:mediapipe-assets
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev
```

Open `http://localhost:3000`.

## Checks

```bash
cd detector-client
npm run lint
npm run build

cd ../detector-server
.venv/bin/python -c "from app.main import get_face_app; get_face_app(); print('model ready')"
curl http://127.0.0.1:8000/health
```
