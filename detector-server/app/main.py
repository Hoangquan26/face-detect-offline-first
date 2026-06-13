import io
import os
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
import psycopg
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from insightface.app import FaceAnalysis
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointIdsList, PointStruct, VectorParams

BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://gym:gym@localhost:5432/gym_faces")
MODEL_ROOT = Path(os.getenv("INSIGHTFACE_MODEL_ROOT", BASE_DIR))
MODEL_NAME = os.getenv("INSIGHTFACE_MODEL_NAME", "buffalo_l")
ONLINE_MODEL_KEY = os.getenv("ONLINE_MODEL_KEY", MODEL_NAME)
OFFLINE_MODEL_NAME = os.getenv("OFFLINE_INSIGHTFACE_MODEL_NAME", "buffalo_sc")
OFFLINE_MODEL_KEY = os.getenv("OFFLINE_MODEL_KEY", OFFLINE_MODEL_NAME)
MATCH_THRESHOLD = float(os.getenv("MATCH_THRESHOLD", "0.45"))
OFFLINE_MATCH_THRESHOLD = float(os.getenv("OFFLINE_MATCH_THRESHOLD", "0.45"))
MATCH_MARGIN = float(os.getenv("MATCH_MARGIN", "0.03"))
OFFLINE_MATCH_MARGIN = float(os.getenv("OFFLINE_MATCH_MARGIN", "0.04"))
FACE_SEARCH_TOP_K = int(os.getenv("FACE_SEARCH_TOP_K", "10"))
CHECKIN_COOLDOWN_SECONDS = int(os.getenv("CHECKIN_COOLDOWN_SECONDS", "30"))
DET_SIZE = int(os.getenv("INSIGHTFACE_DET_SIZE", "640"))
MIN_DETECT_SIDE = int(os.getenv("MIN_DETECT_SIDE", "640"))
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "gym_face_embeddings")
OFFLINE_QDRANT_COLLECTION = os.getenv("OFFLINE_QDRANT_COLLECTION", f"{QDRANT_COLLECTION}_{OFFLINE_MODEL_KEY}")

app = FastAPI(title="Gym Face Recognition API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

face_apps: dict[str, FaceAnalysis] = {}
qdrant_client: QdrantClient | None = None

class CreateMemberRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    display_name: str | None = Field(default=None, alias="displayName")
    external_id: str | None = Field(default=None, alias="externalId")


class UpdateMemberRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    display_name: str | None = Field(default=None, alias="displayName")
    external_id: str | None = Field(default=None, alias="externalId")


class OfflineCheckinEvent(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    idempotency_key: str = Field(alias="idempotencyKey", min_length=8, max_length=128)
    member_id: str | None = Field(default=None, alias="memberId")
    score: float | None = None
    accepted: bool = False
    reason: str = Field(default="Offline check-in", max_length=160)
    model_key: str = Field(default=OFFLINE_MODEL_KEY, alias="modelKey")
    checked_in_at: datetime = Field(alias="checkedInAt")


class OfflineCheckinSyncRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    device_id: str = Field(alias="deviceId", min_length=4, max_length=128)
    events: list[OfflineCheckinEvent] = Field(default_factory=list, max_length=100)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


def connect() -> psycopg.Connection:
    return psycopg.connect(DATABASE_URL, row_factory=dict_row)


def get_qdrant() -> QdrantClient:
    global qdrant_client

    if qdrant_client is None:
        qdrant_client = QdrantClient(url=QDRANT_URL)

    return qdrant_client


def init_db() -> None:
    with connect() as db:
        db.execute(
            """
            CREATE TABLE IF NOT EXISTS members (
              id UUID PRIMARY KEY,
              display_name TEXT NOT NULL,
              external_id TEXT,
              created_at TIMESTAMPTZ NOT NULL
            );
            """
        )

        db.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
              id UUID PRIMARY KEY,
              member_id UUID NOT NULL REFERENCES members(id) ON DELETE CASCADE,
              model_key TEXT,
              collection_name TEXT,
              dim INTEGER NOT NULL,
              quality REAL NOT NULL,
              created_at TIMESTAMPTZ NOT NULL
            );
            """
        )

        db.execute(
            """
            CREATE TABLE IF NOT EXISTS checkins (
              id UUID PRIMARY KEY,
              member_id UUID REFERENCES members(id) ON DELETE SET NULL,
              score REAL,
              accepted BOOLEAN NOT NULL,
              reason TEXT NOT NULL,
              source TEXT,
              device_id TEXT,
              client_event_id TEXT,
              model_key TEXT,
              checked_in_at TIMESTAMPTZ,
              created_at TIMESTAMPTZ NOT NULL
            );
            """
        )

        db.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS model_key TEXT")
        db.execute("ALTER TABLE embeddings ADD COLUMN IF NOT EXISTS collection_name TEXT")
        db.execute("UPDATE embeddings SET model_key = %s WHERE model_key IS NULL", (ONLINE_MODEL_KEY,))
        db.execute("UPDATE embeddings SET collection_name = %s WHERE collection_name IS NULL", (QDRANT_COLLECTION,))
        db.execute("ALTER TABLE embeddings ALTER COLUMN model_key SET NOT NULL")
        db.execute("ALTER TABLE embeddings ALTER COLUMN collection_name SET NOT NULL")

        db.execute("ALTER TABLE checkins ADD COLUMN IF NOT EXISTS source TEXT")
        db.execute("ALTER TABLE checkins ADD COLUMN IF NOT EXISTS device_id TEXT")
        db.execute("ALTER TABLE checkins ADD COLUMN IF NOT EXISTS client_event_id TEXT")
        db.execute("ALTER TABLE checkins ADD COLUMN IF NOT EXISTS model_key TEXT")
        db.execute("ALTER TABLE checkins ADD COLUMN IF NOT EXISTS checked_in_at TIMESTAMPTZ")
        db.execute("UPDATE checkins SET source = 'online' WHERE source IS NULL")
        db.execute("UPDATE checkins SET model_key = %s WHERE model_key IS NULL", (ONLINE_MODEL_KEY,))
        db.execute("UPDATE checkins SET checked_in_at = created_at WHERE checked_in_at IS NULL")
        db.execute("ALTER TABLE checkins ALTER COLUMN source SET DEFAULT 'online'")
        db.execute("ALTER TABLE checkins ALTER COLUMN source SET NOT NULL")
        db.execute("ALTER TABLE checkins ALTER COLUMN checked_in_at SET NOT NULL")

        db.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_member_id ON embeddings(member_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_embeddings_model_key_member_id ON embeddings(model_key, member_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_checkins_member_id_created_at ON checkins(member_id, created_at DESC)")
        db.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_checkins_device_event_unique
            ON checkins(device_id, client_event_id)
            WHERE client_event_id IS NOT NULL
            """
        )


def qdrant_collection_exists(collection_name: str = QDRANT_COLLECTION) -> bool:
    try:
        return get_qdrant().collection_exists(collection_name)
    except Exception:
        return False


def ensure_qdrant_collection(collection_name: str, dim: int) -> None:
    client = get_qdrant()
    if client.collection_exists(collection_name):
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )


def get_face_app(model_name: str = MODEL_NAME) -> FaceAnalysis:
    if model_name not in face_apps:
        MODEL_ROOT.mkdir(parents=True, exist_ok=True)
        face_app = FaceAnalysis(name=model_name, root=str(MODEL_ROOT), providers=["CPUExecutionProvider"])
        face_app.prepare(ctx_id=-1, det_size=(DET_SIZE, DET_SIZE))
        face_apps[model_name] = face_app

    return face_apps[model_name]


def model_pack_ready(model_name: str) -> bool:
    model_dir = MODEL_ROOT / "models" / model_name
    return model_dir.exists() and any(model_dir.glob("*.onnx"))


def decode_image(contents: bytes) -> np.ndarray:
    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as error:
        raise HTTPException(status_code=400, detail="Invalid image upload") from error

    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def maybe_upscale_for_detection(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    short_side = min(width, height)
    if short_side >= MIN_DETECT_SIDE:
        return image

    scale = MIN_DETECT_SIDE / short_side
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def select_face(image: np.ndarray, model_name: str = MODEL_NAME):
    faces = get_face_app(model_name).get(image)
    if not faces:
        image = maybe_upscale_for_detection(image)
        faces = get_face_app(model_name).get(image)

    if not faces:
        height, width = image.shape[:2]
        raise HTTPException(status_code=422, detail=f"No face detected in uploaded image ({width}x{height})")

    faces = sorted(
        faces,
        key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])),
        reverse=True,
    )
    return faces[0]


def embedding_from_face(face) -> np.ndarray:
    embedding = np.asarray(face.normed_embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding)
    if norm == 0:
        raise HTTPException(status_code=422, detail="Invalid embedding")

    return embedding / norm


def embedding_from_image(image: np.ndarray, model_name: str = MODEL_NAME) -> tuple[np.ndarray, float]:
    selected_face = select_face(image, model_name)
    embedding = embedding_from_face(selected_face)
    quality = float(getattr(selected_face, "det_score", 0.0) or 0.0)
    return embedding, quality


async def image_from_upload(face: UploadFile) -> np.ndarray:
    if not face.content_type or not face.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Upload must be an image")

    contents = await face.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty image upload")

    return decode_image(contents)


async def embedding_from_upload(face: UploadFile, model_name: str = MODEL_NAME) -> tuple[np.ndarray, float]:
    image = await image_from_upload(face)
    return embedding_from_image(image, model_name)


async def dual_embeddings_from_upload(face: UploadFile) -> list[dict]:
    image = await image_from_upload(face)
    online_embedding, online_quality = embedding_from_image(image, MODEL_NAME)
    offline_embedding, offline_quality = embedding_from_image(image, OFFLINE_MODEL_NAME)
    return [
        {
            "model_key": ONLINE_MODEL_KEY,
            "collection_name": QDRANT_COLLECTION,
            "embedding": online_embedding,
            "quality": online_quality,
        },
        {
            "model_key": OFFLINE_MODEL_KEY,
            "collection_name": OFFLINE_QDRANT_COLLECTION,
            "embedding": offline_embedding,
            "quality": offline_quality,
        },
    ]


def serialize_datetime(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def member_response(row: dict, embedding_count: int | None = None) -> dict:
    total_count = int(embedding_count if embedding_count is not None else row["embedding_count"])
    return {
        "id": str(row["id"]),
        "displayName": row["display_name"],
        "externalId": row["external_id"],
        "embeddingCount": total_count,
        "onlineEmbeddingCount": int(row.get("online_embedding_count", 0)),
        "offlineEmbeddingCount": int(row.get("offline_embedding_count", 0)),
        "createdAt": serialize_datetime(row["created_at"]),
    }


def fetch_member(member_id: str) -> dict:
    with connect() as db:
        row = db.execute(
            """
            SELECT
              members.*,
              COUNT(embeddings.id) AS embedding_count,
              COUNT(embeddings.id) FILTER (WHERE embeddings.model_key = %s) AS online_embedding_count,
              COUNT(embeddings.id) FILTER (WHERE embeddings.model_key = %s) AS offline_embedding_count
            FROM members
            LEFT JOIN embeddings ON embeddings.member_id = members.id
            WHERE members.id = %s
            GROUP BY members.id
            """,
            (ONLINE_MODEL_KEY, OFFLINE_MODEL_KEY, member_id),
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail="Member not found")

    return row


def create_member_record(display_name: str, external_id: str | None) -> dict:
    clean_name = display_name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="displayName is required")

    member_id = str(uuid.uuid4())
    created_at = iso_now()
    with connect() as db:
        db.execute(
            """
            INSERT INTO members (id, display_name, external_id, created_at)
            VALUES (%s, %s, %s, %s)
            """,
            (member_id, clean_name, external_id, created_at),
        )

    return {
        "id": member_id,
        "displayName": clean_name,
        "externalId": external_id,
        "embeddingCount": 0,
        "onlineEmbeddingCount": 0,
        "offlineEmbeddingCount": 0,
        "createdAt": created_at,
    }


def store_embedding(member_id: str, model_key: str, collection_name: str, embedding: np.ndarray, quality: float) -> dict:
    embedding_id = str(uuid.uuid4())
    dim = int(embedding.shape[0])
    created_at = iso_now()
    ensure_qdrant_collection(collection_name, dim)

    with connect() as db:
        db.execute(
            """
            INSERT INTO embeddings (id, member_id, model_key, collection_name, dim, quality, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (embedding_id, member_id, model_key, collection_name, dim, quality, created_at),
        )

    try:
        get_qdrant().upsert(
            collection_name=collection_name,
            points=[
                PointStruct(
                    id=embedding_id,
                    vector=embedding.astype(float).tolist(),
                    payload={
                        "member_id": member_id,
                        "model_key": model_key,
                        "quality": quality,
                        "created_at": created_at,
                    },
                )
            ],
        )
    except Exception as error:
        with connect() as db:
            db.execute("DELETE FROM embeddings WHERE id = %s", (embedding_id,))
        raise HTTPException(status_code=503, detail="Vector store unavailable") from error

    return {"embeddingId": embedding_id, "modelKey": model_key, "dim": dim, "quality": quality}


def delete_qdrant_points(rows: list[dict]) -> None:
    points_by_collection: dict[str, list[str]] = {}
    for row in rows:
        collection_name = row.get("collection_name") or QDRANT_COLLECTION
        points_by_collection.setdefault(collection_name, []).append(str(row["id"]))

    for collection_name, point_ids in points_by_collection.items():
        if point_ids and qdrant_collection_exists(collection_name):
            get_qdrant().delete(collection_name=collection_name, points_selector=PointIdsList(points=point_ids))


def group_vector_matches(results) -> list[dict]:
    grouped: dict[str, dict] = {}

    for result in results:
        payload = result.payload or {}
        member_id = payload.get("member_id")
        if not member_id:
            continue

        member_id = str(member_id)
        score = float(result.score)
        current = grouped.get(member_id)
        if current is None or score > current["score"]:
            grouped[member_id] = {
                "memberId": member_id,
                "score": score,
                "embeddingId": str(result.id),
            }

    return sorted(grouped.values(), key=lambda item: item["score"], reverse=True)


def store_dual_embeddings(member_id: str, embeddings: list[dict]) -> list[dict]:
    stored = []
    try:
        for item in embeddings:
            stored.append(
                store_embedding(
                    member_id,
                    item["model_key"],
                    item["collection_name"],
                    item["embedding"],
                    item["quality"],
                )
            )
    except Exception:
        with connect() as db:
            rows = db.execute("SELECT id, collection_name FROM embeddings WHERE member_id = %s", (member_id,)).fetchall()
            db.execute("DELETE FROM embeddings WHERE member_id = %s", (member_id,))
        delete_qdrant_points(rows)
        raise

    return stored


def record_checkin(
    member_id: str | None,
    score: float | None,
    accepted: bool,
    reason: str,
    *,
    source: str = "online",
    model_key: str = ONLINE_MODEL_KEY,
    checked_in_at: datetime | str | None = None,
    device_id: str | None = None,
    client_event_id: str | None = None,
) -> str:
    checkin_id = str(uuid.uuid4())
    checked_in = checked_in_at or iso_now()
    with connect() as db:
        db.execute(
            """
            INSERT INTO checkins (
              id, member_id, score, accepted, reason, source, device_id,
              client_event_id, model_key, checked_in_at, created_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                checkin_id,
                member_id,
                score,
                accepted,
                reason,
                source,
                device_id,
                client_event_id,
                model_key,
                checked_in,
                iso_now(),
            ),
        )
    return checkin_id


def is_in_cooldown(member_id: str) -> bool:
    cooldown_start = utc_now() - timedelta(seconds=CHECKIN_COOLDOWN_SECONDS)
    with connect() as db:
        row = db.execute(
            """
            SELECT created_at FROM checkins
            WHERE member_id = %s AND accepted = TRUE
            ORDER BY created_at DESC
            LIMIT 1
            """,
            (member_id,),
        ).fetchone()

    if not row:
        return False

    checked_at = row["created_at"]
    if isinstance(checked_at, str):
        try:
            checked_at = datetime.fromisoformat(checked_at)
        except ValueError:
            return False

    if not isinstance(checked_at, datetime):
        return False

    return checked_at > cooldown_start


@app.on_event("startup")
def startup() -> None:
    init_db()
    get_face_app(MODEL_NAME)


@app.get("/health")
def health() -> dict:
    db_ready = False
    qdrant_ready = False
    model_ready = False
    offline_model_ready = False
    embedding_count = 0
    offline_embedding_count = 0

    try:
        init_db()
        with connect() as db:
            row = db.execute("SELECT COUNT(*) AS count FROM embeddings").fetchone()
            embedding_count = int(row["count"] if row else 0)
            row = db.execute(
                "SELECT COUNT(*) AS count FROM embeddings WHERE model_key = %s",
                (OFFLINE_MODEL_KEY,),
            ).fetchone()
            offline_embedding_count = int(row["count"] if row else 0)
        db_ready = True
    except Exception:
        db_ready = False

    try:
        get_face_app(MODEL_NAME)
        model_ready = True
    except Exception:
        model_ready = False

    offline_model_ready = OFFLINE_MODEL_NAME in face_apps or model_pack_ready(OFFLINE_MODEL_NAME)

    try:
        get_qdrant().get_collections()
        qdrant_ready = True
    except Exception:
        qdrant_ready = False

    return {
        "ok": model_ready and db_ready and qdrant_ready,
        "modelReady": model_ready,
        "offlineModelReady": offline_model_ready,
        "dbReady": db_ready,
        "qdrantReady": qdrant_ready,
        "qdrantCollection": QDRANT_COLLECTION,
        "offlineQdrantCollection": OFFLINE_QDRANT_COLLECTION,
        "embeddingCount": embedding_count,
        "offlineEmbeddingCount": offline_embedding_count,
        "modelName": MODEL_NAME,
        "modelKey": ONLINE_MODEL_KEY,
        "offlineModelName": OFFLINE_MODEL_NAME,
        "offlineModelKey": OFFLINE_MODEL_KEY,
        "threshold": MATCH_THRESHOLD,
        "offlineThreshold": OFFLINE_MATCH_THRESHOLD,
        "margin": MATCH_MARGIN,
        "offlineMargin": OFFLINE_MATCH_MARGIN,
        "topK": FACE_SEARCH_TOP_K,
        "cooldownSeconds": CHECKIN_COOLDOWN_SECONDS,
    }


@app.get("/members")
def list_members() -> dict:
    with connect() as db:
        rows = db.execute(
            """
            SELECT
              members.*,
              COUNT(embeddings.id) AS embedding_count,
              COUNT(embeddings.id) FILTER (WHERE embeddings.model_key = %s) AS online_embedding_count,
              COUNT(embeddings.id) FILTER (WHERE embeddings.model_key = %s) AS offline_embedding_count
            FROM members
            LEFT JOIN embeddings ON embeddings.member_id = members.id
            GROUP BY members.id
            ORDER BY members.created_at DESC
            """,
            (ONLINE_MODEL_KEY, OFFLINE_MODEL_KEY),
        ).fetchall()

    return {"members": [member_response(row) for row in rows]}


@app.post("/members")
def create_member(payload: CreateMemberRequest) -> dict:
    return create_member_record(payload.display_name or "", payload.external_id)


@app.get("/members/{member_id}")
def get_member(member_id: str) -> dict:
    return member_response(fetch_member(member_id))


@app.patch("/members/{member_id}")
def update_member(member_id: str, payload: UpdateMemberRequest) -> dict:
    fetch_member(member_id)

    updates = []
    values = []
    if "display_name" in payload.model_fields_set:
        display_name = (payload.display_name or "").strip()
        if not display_name:
            raise HTTPException(status_code=400, detail="displayName is required")
        updates.append("display_name = %s")
        values.append(display_name)

    if "external_id" in payload.model_fields_set:
        external_id = payload.external_id.strip() if payload.external_id else None
        updates.append("external_id = %s")
        values.append(external_id)

    if updates:
        values.append(member_id)
        with connect() as db:
            db.execute(f"UPDATE members SET {', '.join(updates)} WHERE id = %s", values)

    return member_response(fetch_member(member_id))


@app.delete("/members/{member_id}")
def delete_member(member_id: str) -> dict:
    fetch_member(member_id)
    with connect() as db:
        embedding_rows = db.execute("SELECT id, collection_name FROM embeddings WHERE member_id = %s", (member_id,)).fetchall()
        db.execute("DELETE FROM embeddings WHERE member_id = %s", (member_id,))
        db.execute("UPDATE checkins SET member_id = NULL WHERE member_id = %s", (member_id,))
        db.execute("DELETE FROM members WHERE id = %s", (member_id,))

    delete_qdrant_points(embedding_rows)

    return {"deleted": True, "id": member_id}


@app.post("/members/enroll")
async def create_member_with_face(
    displayName: Annotated[str, Form()],
    face: Annotated[UploadFile, File(...)],
    externalId: Annotated[str | None, Form()] = None,
) -> dict:
    embeddings = await dual_embeddings_from_upload(face)
    member = create_member_record(displayName, externalId)
    try:
        enrollments = store_dual_embeddings(member["id"], embeddings)
    except Exception:
        with connect() as db:
            db.execute("DELETE FROM members WHERE id = %s", (member["id"],))
        raise
    member["embeddingCount"] = len(enrollments)
    member["onlineEmbeddingCount"] = 1
    member["offlineEmbeddingCount"] = 1
    return {"member": member, "embeddings": enrollments}


@app.post("/members/{member_id}/enroll")
async def enroll_member(member_id: str, face: Annotated[UploadFile, File(...)]) -> dict:
    with connect() as db:
        member = db.execute("SELECT id FROM members WHERE id = %s", (member_id,)).fetchone()
        if not member:
            raise HTTPException(status_code=404, detail="Member not found")

    embeddings = await dual_embeddings_from_upload(face)
    enrollments = store_dual_embeddings(member_id, embeddings)
    return {"embeddings": enrollments}


@app.post("/checkins/recognize")
async def recognize(face: Annotated[UploadFile, File(...)]) -> dict:
    probe, quality = await embedding_from_upload(face)

    with connect() as db:
        row = db.execute("SELECT COUNT(*) AS count FROM embeddings WHERE model_key = %s", (ONLINE_MODEL_KEY,)).fetchone()
        embedding_count = int(row["count"] if row else 0)

    if embedding_count == 0 or not qdrant_collection_exists(QDRANT_COLLECTION):
        record_checkin(None, None, False, "No enrolled members")
        return {
            "accepted": False,
            "member": None,
            "score": None,
            "secondScore": None,
            "threshold": MATCH_THRESHOLD,
            "margin": MATCH_MARGIN,
            "topK": FACE_SEARCH_TOP_K,
            "reason": "No enrolled members",
            "quality": quality,
            "matches": [],
        }

    try:
        results = get_qdrant().search(
            collection_name=QDRANT_COLLECTION,
            query_vector=probe.astype(float).tolist(),
            limit=FACE_SEARCH_TOP_K,
            with_payload=True,
        )
    except Exception as error:
        raise HTTPException(status_code=503, detail="Vector search unavailable") from error

    if not results:
        record_checkin(None, None, False, "No vector match")
        return {
            "accepted": False,
            "member": None,
            "score": None,
            "secondScore": None,
            "threshold": MATCH_THRESHOLD,
            "margin": MATCH_MARGIN,
            "topK": FACE_SEARCH_TOP_K,
            "reason": "No vector match",
            "quality": quality,
            "matches": [],
        }

    matches = group_vector_matches(results)

    if not matches:
        record_checkin(None, None, False, "No member match")
        return {
            "accepted": False,
            "member": None,
            "score": None,
            "secondScore": None,
            "threshold": MATCH_THRESHOLD,
            "margin": MATCH_MARGIN,
            "topK": FACE_SEARCH_TOP_K,
            "reason": "No member match",
            "quality": quality,
            "matches": [],
        }

    best = matches[0]
    second = matches[1] if len(matches) > 1 else None
    best_score = best["score"]
    second_score = second["score"] if second else None
    member_id = best["memberId"]

    if best_score < MATCH_THRESHOLD:
        record_checkin(None, best_score, False, "Below threshold")
        return {
            "accepted": False,
            "member": None,
            "score": best_score,
            "secondScore": second_score,
            "threshold": MATCH_THRESHOLD,
            "margin": MATCH_MARGIN,
            "topK": FACE_SEARCH_TOP_K,
            "reason": "Below threshold",
            "quality": quality,
            "matches": matches,
        }

    if second_score is not None and best_score - second_score < MATCH_MARGIN:
        record_checkin(None, best_score, False, "Ambiguous match")
        return {
            "accepted": False,
            "member": None,
            "score": best_score,
            "secondScore": second_score,
            "threshold": MATCH_THRESHOLD,
            "margin": MATCH_MARGIN,
            "topK": FACE_SEARCH_TOP_K,
            "reason": "Ambiguous match",
            "quality": quality,
            "matches": matches,
        }

    try:
        member = fetch_member(member_id)
    except HTTPException:
        record_checkin(None, best_score, False, "Matched deleted member")
        return {
            "accepted": False,
            "member": None,
            "score": best_score,
            "secondScore": second_score,
            "threshold": MATCH_THRESHOLD,
            "margin": MATCH_MARGIN,
            "topK": FACE_SEARCH_TOP_K,
            "reason": "Matched deleted member",
            "quality": quality,
            "matches": matches,
        }

    if is_in_cooldown(member_id):
        reason = "Already checked in"
    else:
        reason = "Accepted"

    record_checkin(member_id, best_score, True, reason)
    return {
        "accepted": True,
        "member": {
            "id": member_id,
            "displayName": member["display_name"],
            "externalId": member["external_id"],
            "createdAt": serialize_datetime(member["created_at"]),
        },
        "score": best_score,
        "secondScore": second_score,
        "threshold": MATCH_THRESHOLD,
        "margin": MATCH_MARGIN,
        "topK": FACE_SEARCH_TOP_K,
        "reason": reason,
        "quality": quality,
        "matches": matches,
    }


@app.get("/offline/snapshot")
def offline_snapshot() -> dict:
    with connect() as db:
        member_rows = db.execute(
            """
            SELECT
              members.*,
              COUNT(embeddings.id) AS embedding_count,
              COUNT(embeddings.id) FILTER (WHERE embeddings.model_key = %s) AS online_embedding_count,
              COUNT(embeddings.id) FILTER (WHERE embeddings.model_key = %s) AS offline_embedding_count
            FROM members
            LEFT JOIN embeddings ON embeddings.member_id = members.id
            GROUP BY members.id
            ORDER BY members.created_at DESC
            """,
            (ONLINE_MODEL_KEY, OFFLINE_MODEL_KEY),
        ).fetchall()
        embedding_rows = db.execute(
            """
            SELECT id, member_id, dim, quality, created_at
            FROM embeddings
            WHERE model_key = %s
            ORDER BY created_at ASC
            """,
            (OFFLINE_MODEL_KEY,),
        ).fetchall()

    members = [member_response(row) for row in member_rows]
    member_ids = {member["id"] for member in members}
    embedding_meta = {str(row["id"]): row for row in embedding_rows}
    embeddings = []

    if embedding_meta and qdrant_collection_exists(OFFLINE_QDRANT_COLLECTION):
        offset = None
        while True:
            records, offset = get_qdrant().scroll(
                collection_name=OFFLINE_QDRANT_COLLECTION,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for record in records:
                meta = embedding_meta.get(str(record.id))
                if not meta or str(meta["member_id"]) not in member_ids:
                    continue

                vector = record.vector
                if isinstance(vector, dict):
                    vector = next(iter(vector.values()), None)
                if not vector:
                    continue

                embeddings.append(
                    {
                        "id": str(record.id),
                        "memberId": str(meta["member_id"]),
                        "modelKey": OFFLINE_MODEL_KEY,
                        "dim": int(meta["dim"]),
                        "quality": float(meta["quality"]),
                        "createdAt": serialize_datetime(meta["created_at"]),
                        "vector": vector,
                    }
                )
            if offset is None:
                break

    return {
        "modelKey": OFFLINE_MODEL_KEY,
        "modelName": OFFLINE_MODEL_NAME,
        "threshold": OFFLINE_MATCH_THRESHOLD,
        "margin": OFFLINE_MATCH_MARGIN,
        "topK": FACE_SEARCH_TOP_K,
        "cooldownSeconds": CHECKIN_COOLDOWN_SECONDS,
        "syncedAt": iso_now(),
        "members": members,
        "embeddings": embeddings,
    }


def member_exists(member_id: str | None) -> bool:
    if not member_id:
        return False

    with connect() as db:
        row = db.execute("SELECT id FROM members WHERE id = %s", (member_id,)).fetchone()
    return bool(row)


def existing_offline_checkin(device_id: str, client_event_id: str) -> dict | None:
    with connect() as db:
        return db.execute(
            """
            SELECT id, accepted, reason, created_at
            FROM checkins
            WHERE device_id = %s AND client_event_id = %s
            LIMIT 1
            """,
            (device_id, client_event_id),
        ).fetchone()


def record_offline_event(device_id: str, event: OfflineCheckinEvent) -> dict:
    existing = existing_offline_checkin(device_id, event.idempotency_key)
    if existing:
        return {
            "idempotencyKey": event.idempotency_key,
            "checkinId": str(existing["id"]),
            "status": "duplicate",
            "accepted": bool(existing["accepted"]),
            "reason": existing["reason"],
        }

    accepted = bool(event.accepted)
    reason = event.reason or "Offline check-in"
    member_id = event.member_id

    if event.model_key != OFFLINE_MODEL_KEY:
        accepted = False
        member_id = None
        reason = "Unsupported offline model"
    elif accepted and (event.score is None or event.score < OFFLINE_MATCH_THRESHOLD):
        accepted = False
        member_id = None
        reason = "Below offline threshold"
    elif accepted and not member_exists(member_id):
        accepted = False
        member_id = None
        reason = "Offline member missing"

    try:
        checkin_id = record_checkin(
            member_id,
            event.score,
            accepted,
            reason,
            source="offline_client",
            model_key=event.model_key,
            checked_in_at=event.checked_in_at,
            device_id=device_id,
            client_event_id=event.idempotency_key,
        )
    except UniqueViolation:
        existing = existing_offline_checkin(device_id, event.idempotency_key)
        if not existing:
            raise
        return {
            "idempotencyKey": event.idempotency_key,
            "checkinId": str(existing["id"]),
            "status": "duplicate",
            "accepted": bool(existing["accepted"]),
            "reason": existing["reason"],
        }

    return {
        "idempotencyKey": event.idempotency_key,
        "checkinId": checkin_id,
        "status": "stored",
        "accepted": accepted,
        "reason": reason,
    }


@app.post("/offline/checkins/sync")
def sync_offline_checkins(payload: OfflineCheckinSyncRequest) -> dict:
    results = [record_offline_event(payload.device_id, event) for event in payload.events]
    return {
        "deviceId": payload.device_id,
        "stored": sum(1 for result in results if result["status"] == "stored"),
        "duplicates": sum(1 for result in results if result["status"] == "duplicate"),
        "results": results,
    }
