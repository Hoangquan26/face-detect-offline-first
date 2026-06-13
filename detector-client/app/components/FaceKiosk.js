"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  Camera,
  CheckCircle2,
  CircleAlert,
  Database,
  Dumbbell,
  Eye,
  Loader2,
  Pencil,
  Plus,
  RefreshCw,
  Save,
  ShieldCheck,
  Trash2,
  UserRound,
  UsersRound,
  WifiOff,
  X,
} from "lucide-react";
import {
  addPendingCheckin,
  countPendingCheckins,
  listPendingCheckins,
  loadOfflineSnapshot,
  removePendingCheckins,
  replaceOfflineSnapshot,
} from "../lib/offlineFaceStore";

const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000";
const OFFLINE_FACE_MODEL_PATH = process.env.NEXT_PUBLIC_OFFLINE_FACE_MODEL_PATH || "/models/buffalo_sc/w600k_mbf.onnx";
const OFFLINE_DEVICE_ID_KEY = "gym-face-device-id";
const DETECTION_INTERVAL_MS = 120;
const RECOGNITION_INTERVAL_MS = 1800;
const ENROLL_TARGET = 3;
const UPLOAD_MAX_WIDTH = 960;
const OFFLINE_FACE_SIZE = 112;
const ARCFACE_TEMPLATE = {
  leftEye: [38.2946, 51.6963],
  rightEye: [73.5318, 51.5014],
  nose: [56.0252, 71.7366],
};

function getBox(detection) {
  const box = detection?.boundingBox || {};
  return {
    originX: box.originX ?? box.origin_x ?? 0,
    originY: box.originY ?? box.origin_y ?? 0,
    width: box.width ?? 0,
    height: box.height ?? 0,
  };
}

function getScore(detection) {
  const category = detection?.categories?.[0] || {};
  return category.score ?? category.confidence ?? 0;
}

function normalizedKeypointToPixels(keypoint, video) {
  const x = keypoint.x <= 1 ? keypoint.x * video.videoWidth : keypoint.x;
  const y = keypoint.y <= 1 ? keypoint.y * video.videoHeight : keypoint.y;
  return [x, y];
}

function getFaceAlignmentPoints(detection, video) {
  const keypoints = detection?.keypoints || [];
  if (keypoints.length < 3) return null;

  const eyes = [
    normalizedKeypointToPixels(keypoints[0], video),
    normalizedKeypointToPixels(keypoints[1], video),
  ].sort((a, b) => a[0] - b[0]);
  const nose = normalizedKeypointToPixels(keypoints[2], video);

  return {
    source: [eyes[0], eyes[1], nose],
    target: [ARCFACE_TEMPLATE.leftEye, ARCFACE_TEMPLATE.rightEye, ARCFACE_TEMPLATE.nose],
  };
}

function affineFromPoints(source, target) {
  const [[x0, y0], [x1, y1], [x2, y2]] = source;
  const [[u0, v0], [u1, v1], [u2, v2]] = target;
  const denominator = x0 * (y1 - y2) + x1 * (y2 - y0) + x2 * (y0 - y1);

  if (Math.abs(denominator) < 0.001) return null;

  const a = (u0 * (y1 - y2) + u1 * (y2 - y0) + u2 * (y0 - y1)) / denominator;
  const c = (u0 * (x2 - x1) + u1 * (x0 - x2) + u2 * (x1 - x0)) / denominator;
  const e =
    (u0 * (x1 * y2 - x2 * y1) + u1 * (x2 * y0 - x0 * y2) + u2 * (x0 * y1 - x1 * y0)) / denominator;

  const b = (v0 * (y1 - y2) + v1 * (y2 - y0) + v2 * (y0 - y1)) / denominator;
  const d = (v0 * (x2 - x1) + v1 * (x0 - x2) + v2 * (x1 - x0)) / denominator;
  const f =
    (v0 * (x1 * y2 - x2 * y1) + v1 * (x2 * y0 - x0 * y2) + v2 * (x0 * y1 - x1 * y0)) / denominator;

  return { a, b, c, d, e, f };
}

function formatPercent(value) {
  if (typeof value !== "number" || Number.isNaN(value)) return "0%";
  return `${Math.round(value * 100)}%`;
}

function getDeviceId() {
  if (typeof window === "undefined") return "server";

  const existing = window.localStorage.getItem(OFFLINE_DEVICE_ID_KEY);
  if (existing) return existing;

  const next = window.crypto?.randomUUID?.() || `device-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  window.localStorage.setItem(OFFLINE_DEVICE_ID_KEY, next);
  return next;
}

function normalizeVector(vector) {
  let norm = 0;
  for (let index = 0; index < vector.length; index += 1) {
    norm += vector[index] * vector[index];
  }

  norm = Math.sqrt(norm);
  if (!norm) return null;

  const normalized = new Float32Array(vector.length);
  for (let index = 0; index < vector.length; index += 1) {
    normalized[index] = vector[index] / norm;
  }
  return normalized;
}

function cosineTopKGrouped(query, embeddings, topK) {
  const vectorMatches = [];

  for (const embedding of embeddings) {
    const vector = embedding.vector;
    if (!vector || vector.length !== query.length) continue;

    let score = 0;
    for (let index = 0; index < query.length; index += 1) {
      score += query[index] * vector[index];
    }

    vectorMatches.push({ embedding, score });
  }

  const memberMatches = new Map();
  vectorMatches
    .sort((a, b) => b.score - a.score)
    .slice(0, topK)
    .forEach((match) => {
      const memberId = match.embedding.memberId;
      const current = memberMatches.get(memberId);
      if (!current || match.score > current.score) {
        memberMatches.set(memberId, {
          memberId,
          embeddingId: match.embedding.id,
          score: match.score,
        });
      }
    });

  return Array.from(memberMatches.values()).sort((a, b) => b.score - a.score);
}

function StatusBadge({ tone = "neutral", icon: Icon, children }) {
  const tones = {
    neutral: "border-slate-200 bg-white text-slate-700",
    ready: "border-emerald-200 bg-emerald-50 text-emerald-700",
    warn: "border-amber-200 bg-amber-50 text-amber-800",
    danger: "border-rose-200 bg-rose-50 text-rose-700",
  };

  return (
    <span className={`inline-flex items-center gap-2 rounded-md border px-2.5 py-1 text-xs font-medium ${tones[tone]}`}>
      {Icon ? <Icon aria-hidden className="h-3.5 w-3.5" /> : null}
      {children}
    </span>
  );
}

function Metric({ label, value }) {
  return (
    <div className="rounded-md border border-slate-200 bg-white px-3 py-2">
      <div className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate-500">{label}</div>
      <div className="mt-1 text-lg font-semibold text-slate-950">{value}</div>
    </div>
  );
}

export default function FaceKiosk() {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const cropCanvasRef = useRef(null);
  const detectorRef = useRef(null);
  const streamRef = useRef(null);
  const animationRef = useRef(null);
  const apiStateRef = useRef("checking");
  const detectionRef = useRef(null);
  const activeScreenRef = useRef("enroll");
  const enrollBusyRef = useRef(false);
  const pendingEnrollRef = useRef(null);
  const recognitionAcceptedRef = useRef(false);
  const lastDetectionRef = useRef(0);
  const lastRecognitionRef = useRef(0);
  const recognitionBusyRef = useRef(false);
  const offlineFaceSessionRef = useRef(null);
  const offlineCacheRef = useRef({ members: [], embeddings: [], meta: null });
  const offlineCooldownRef = useRef(new Map());

  const [cameraState, setCameraState] = useState("idle");
  const [cameraDevices, setCameraDevices] = useState([]);
  const [selectedCameraId, setSelectedCameraId] = useState("");
  const [modelState, setModelState] = useState("loading");
  const [apiState, setApiState] = useState("checking");
  const [message, setMessage] = useState("Initializing");
  const [detection, setDetection] = useState(null);
  const [recognition, setRecognition] = useState(null);
  const [members, setMembers] = useState([]);
  const [activeScreen, setActiveScreen] = useState("enroll");
  const [selectedMember, setSelectedMember] = useState(null);
  const [editingMemberId, setEditingMemberId] = useState(null);
  const [editDisplayName, setEditDisplayName] = useState("");
  const [editExternalId, setEditExternalId] = useState("");
  const [memberActionBusy, setMemberActionBusy] = useState(false);
  const [memberName, setMemberName] = useState("");
  const [externalId, setExternalId] = useState("");
  const [enrollState, setEnrollState] = useState({ busy: false, captures: 0, member: null, pending: false });
  const [offlineState, setOfflineState] = useState({
    cacheStatus: "loading",
    modelStatus: "idle",
    embeddingCount: 0,
    pendingCount: 0,
    modelKey: null,
    syncedAt: null,
  });

  const primaryMember = recognition?.accepted ? recognition.member : null;
  const detectionScore = detection ? getScore(detection) : 0;

  const systemTone = useMemo(() => {
    if (apiState === "offline" || cameraState === "denied" || modelState === "error") return "danger";
    if (apiState === "ready" && cameraState === "ready" && modelState === "ready") return "ready";
    return "warn";
  }, [apiState, cameraState, modelState]);

  const apiFetch = useCallback(async (path, options) => {
    const response = await fetch(`${API_BASE_URL}${path}`, options);
    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
      throw new Error(data.detail || data.reason || `HTTP ${response.status}`);
    }

    return data;
  }, []);

  const applyOfflineSnapshot = useCallback((snapshot) => {
    const membersById = new Map((snapshot.members || []).map((member) => [member.id, member]));
    offlineCacheRef.current = {
      members: snapshot.members || [],
      membersById,
      embeddings: snapshot.embeddings || [],
      meta: snapshot.meta || null,
    };
    setOfflineState((current) => ({
      ...current,
      cacheStatus: "ready",
      embeddingCount: snapshot.embeddings?.length || 0,
      modelKey: snapshot.meta?.modelKey || null,
      syncedAt: snapshot.meta?.syncedAt || null,
    }));
  }, []);

  const refreshOfflinePendingCount = useCallback(async () => {
    try {
      const pendingCount = await countPendingCheckins();
      setOfflineState((current) => ({ ...current, pendingCount }));
      return pendingCount;
    } catch {
      return 0;
    }
  }, []);

  const loadLocalOfflineSnapshot = useCallback(async () => {
    try {
      const snapshot = await loadOfflineSnapshot();
      applyOfflineSnapshot(snapshot);
      await refreshOfflinePendingCount();
    } catch {
      setOfflineState((current) => ({ ...current, cacheStatus: "error" }));
    }
  }, [applyOfflineSnapshot, refreshOfflinePendingCount]);

  const syncOfflineSnapshot = useCallback(async () => {
    const snapshot = await apiFetch("/offline/snapshot");
    await replaceOfflineSnapshot(snapshot);
    const localSnapshot = await loadOfflineSnapshot();
    applyOfflineSnapshot(localSnapshot);
    setMessage(`Offline cache synced: ${snapshot.embeddings?.length || 0} vectors`);
    return localSnapshot;
  }, [apiFetch, applyOfflineSnapshot]);

  const syncPendingCheckins = useCallback(async () => {
    const events = await listPendingCheckins();
    if (!events.length) {
      await refreshOfflinePendingCount();
      return;
    }

    const eventsToSync = events.map(({ syncStatus, createdAt, ...event }) => event);
    const result = await apiFetch("/offline/checkins/sync", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        deviceId: getDeviceId(),
        events: eventsToSync,
      }),
    });

    const successfulStatuses = new Set(["stored", "duplicate"]);
    let syncedKeys = (result.results || [])
      .filter((item) => successfulStatuses.has(item.status))
      .map((item) => item.idempotencyKey || item.idempotency_key)
      .filter(Boolean);

    if (!syncedKeys.length && (result.stored || result.duplicates)) {
      syncedKeys = eventsToSync.map((event) => event.idempotencyKey).filter(Boolean);
    }

    await removePendingCheckins(syncedKeys);
    await refreshOfflinePendingCount();
    if (syncedKeys.length) {
      setMessage(`Synced ${syncedKeys.length} offline check-ins`);
    }
  }, [apiFetch, refreshOfflinePendingCount]);

  const refreshMembers = useCallback(async () => {
    try {
      const data = await apiFetch("/members");
      const nextMembers = data.members || [];
      setMembers(nextMembers);
      setSelectedMember((current) => {
        if (!current) return null;
        return nextMembers.find((member) => member.id === current.id) || null;
      });
      setApiState("ready");
      return nextMembers;
    } catch {
      setApiState("offline");
      return [];
    }
  }, [apiFetch]);

  const checkHealth = useCallback(async () => {
    try {
      await apiFetch("/health");
      setApiState("ready");
      await refreshMembers();
      await syncOfflineSnapshot();
      await syncPendingCheckins();
    } catch {
      setApiState("offline");
    }
  }, [apiFetch, refreshMembers, syncOfflineSnapshot, syncPendingCheckins]);

  const refreshCameraDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return [];

    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoInputs = devices.filter((device) => device.kind === "videoinput");
    setCameraDevices(videoInputs);
    return videoInputs;
  }, []);

  const drawOverlay = useCallback((currentDetection) => {
    const video = videoRef.current;
    const canvas = overlayRef.current;
    if (!video || !canvas) return;

    const rect = video.getBoundingClientRect();
    canvas.width = rect.width;
    canvas.height = rect.height;

    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);

    if (!currentDetection || !video.videoWidth || !video.videoHeight) return;

    const { originX, originY, width, height } = getBox(currentDetection);
    const scaleX = rect.width / video.videoWidth;
    const scaleY = rect.height / video.videoHeight;
    const x = originX * scaleX;
    const y = originY * scaleY;
    const w = width * scaleX;
    const h = height * scaleY;

    context.lineWidth = 3;
    context.strokeStyle = recognitionAcceptedRef.current ? "#10b981" : "#f59e0b";
    context.fillStyle = recognitionAcceptedRef.current ? "rgba(16, 185, 129, 0.12)" : "rgba(245, 158, 11, 0.12)";
    context.fillRect(x, y, w, h);
    context.strokeRect(x, y, w, h);
  }, []);

  const captureFrameBlob = useCallback(async (targetDetection = detectionRef.current) => {
    const video = videoRef.current;
    const canvas = cropCanvasRef.current;
    if (!video || !canvas || !targetDetection || !video.videoWidth || !video.videoHeight) return null;

    const { width, height } = getBox(targetDetection);
    if (width < 40 || height < 40 || getScore(targetDetection) < 0.55) return null;

    const scale = Math.min(1, UPLOAD_MAX_WIDTH / video.videoWidth);
    canvas.width = Math.round(video.videoWidth * scale);
    canvas.height = Math.round(video.videoHeight * scale);

    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, video.videoWidth, video.videoHeight, 0, 0, canvas.width, canvas.height);

    return new Promise((resolve) => {
      canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.88);
    });
  }, []);

  const createOfflineFaceTensor = useCallback((targetDetection = detectionRef.current, ort) => {
    const video = videoRef.current;
    const canvas = cropCanvasRef.current;
    if (!video || !canvas || !targetDetection || !video.videoWidth || !video.videoHeight) return null;

    const { originX, originY, width, height } = getBox(targetDetection);
    if (width < 40 || height < 40 || getScore(targetDetection) < 0.55) return null;

    const centerX = originX + width / 2;
    const centerY = originY + height / 2;
    const cropSize = Math.max(width * 1.55, height * 1.85);
    const sourceX = Math.max(0, centerX - cropSize / 2);
    const sourceY = Math.max(0, centerY - cropSize / 2);
    const sourceSize = Math.min(cropSize, video.videoWidth - sourceX, video.videoHeight - sourceY);

    canvas.width = OFFLINE_FACE_SIZE;
    canvas.height = OFFLINE_FACE_SIZE;
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.setTransform(1, 0, 0, 1, 0, 0);
    context.clearRect(0, 0, OFFLINE_FACE_SIZE, OFFLINE_FACE_SIZE);

    const alignmentPoints = getFaceAlignmentPoints(targetDetection, video);
    const transform = alignmentPoints ? affineFromPoints(alignmentPoints.source, alignmentPoints.target) : null;

    if (transform) {
      context.setTransform(transform.a, transform.b, transform.c, transform.d, transform.e, transform.f);
      context.drawImage(video, 0, 0, video.videoWidth, video.videoHeight);
      context.setTransform(1, 0, 0, 1, 0, 0);
    } else {
      context.drawImage(video, sourceX, sourceY, sourceSize, sourceSize, 0, 0, OFFLINE_FACE_SIZE, OFFLINE_FACE_SIZE);
    }

    const imageData = context.getImageData(0, 0, OFFLINE_FACE_SIZE, OFFLINE_FACE_SIZE).data;
    const input = new Float32Array(1 * 3 * OFFLINE_FACE_SIZE * OFFLINE_FACE_SIZE);
    const planeSize = OFFLINE_FACE_SIZE * OFFLINE_FACE_SIZE;

    for (let pixel = 0; pixel < planeSize; pixel += 1) {
      const offset = pixel * 4;
      input[pixel] = (imageData[offset] - 127.5) / 127.5;
      input[planeSize + pixel] = (imageData[offset + 1] - 127.5) / 127.5;
      input[planeSize * 2 + pixel] = (imageData[offset + 2] - 127.5) / 127.5;
    }

    return new ort.Tensor("float32", input, [1, 3, OFFLINE_FACE_SIZE, OFFLINE_FACE_SIZE]);
  }, []);

  const offlineEmbeddingFromFace = useCallback(async (targetDetection = detectionRef.current) => {
    const offlineSession = offlineFaceSessionRef.current;
    if (!offlineSession) throw new Error("Offline face model is not ready");

    const tensor = createOfflineFaceTensor(targetDetection, offlineSession.ort);
    if (!tensor) throw new Error("No usable face for offline recognition");

    const output = await offlineSession.session.run({ [offlineSession.inputName]: tensor });
    const raw = output[offlineSession.outputName]?.data;
    if (!raw?.length) throw new Error("Offline model returned no embedding");

    const normalized = normalizeVector(raw);
    if (!normalized) throw new Error("Offline model returned invalid embedding");
    return normalized;
  }, [createOfflineFaceTensor]);

  const recognizeOfflineFace = useCallback(async (targetDetection = detectionRef.current, fallbackReason = "API offline") => {
    const cache = offlineCacheRef.current;
    if (!cache.embeddings?.length) {
      setRecognition({ accepted: false, member: null, score: null, threshold: null, reason: "Offline cache empty" });
      setMessage("Offline cache empty");
      return;
    }

    if (!offlineFaceSessionRef.current) {
      setRecognition({ accepted: false, member: null, score: null, threshold: cache.meta?.threshold, reason: fallbackReason });
      setMessage("Offline model unavailable");
      return;
    }

    const query = await offlineEmbeddingFromFace(targetDetection);
    const threshold = Number(cache.meta?.threshold ?? 0.45);
    const margin = Number(cache.meta?.margin ?? 0.04);
    const topK = Number(cache.meta?.topK ?? 10);
    const matches = cosineTopKGrouped(query, cache.embeddings, topK);
    const best = matches[0] || null;
    const second = matches[1] || null;
    const secondScore = second?.score ?? null;

    if (!best) {
      setRecognition({ accepted: false, member: null, score: null, secondScore: null, threshold, margin, topK, reason: "No offline vector match", matches: [] });
      setMessage("No offline vector match");
      return;
    }

    const member = cache.membersById?.get(best.memberId);
    const passesThreshold = Boolean(member && best.score >= threshold);
    const passesMargin = secondScore == null || best.score - secondScore >= margin;
    const accepted = passesThreshold && passesMargin;
    const reason = accepted ? "Offline accepted" : passesThreshold ? "Offline ambiguous match" : "Below offline threshold";
    const result = {
      accepted,
      member: accepted ? member : null,
      score: best.score,
      secondScore,
      threshold,
      margin,
      topK,
      reason,
      quality: getScore(targetDetection),
      source: "offline_client",
      matches,
    };

    setRecognition(result);
    setMessage(accepted ? "Offline check-in queued" : reason);

    if (!accepted) return;

    const now = Date.now();
    const lastCheckedAt = offlineCooldownRef.current.get(member.id) || 0;
    const cooldownMs = Number(cache.meta?.cooldownSeconds ?? 30) * 1000;
    if (now - lastCheckedAt < cooldownMs) return;

    offlineCooldownRef.current.set(member.id, now);
    await addPendingCheckin({
      idempotencyKey: window.crypto?.randomUUID?.() || `offline-${now}-${Math.random().toString(16).slice(2)}`,
      memberId: member.id,
      score: best.score,
      accepted: true,
      reason,
      modelKey: cache.meta?.modelKey,
      checkedInAt: new Date(now).toISOString(),
    });
    await refreshOfflinePendingCount();
  }, [offlineEmbeddingFromFace, refreshOfflinePendingCount]);

  const recognizeCurrentFace = useCallback(async (targetDetection = detectionRef.current) => {
    const targetScore = targetDetection ? getScore(targetDetection) : 0;
    if (
      recognitionBusyRef.current ||
      enrollBusyRef.current ||
      pendingEnrollRef.current ||
      !targetDetection ||
      targetScore < 0.55
    ) {
      return;
    }

    recognitionBusyRef.current = true;
    try {
      if (apiStateRef.current !== "ready") {
        await recognizeOfflineFace(targetDetection);
        return;
      }

      const blob = await captureFrameBlob(targetDetection);
      if (!blob) return;

      const body = new FormData();
      body.append("face", blob, "face.jpg");
      const result = await apiFetch("/checkins/recognize", { method: "POST", body });
      setRecognition(result);
      setMessage(result.accepted ? "Member recognized" : result.reason || "Unknown face");
      await syncPendingCheckins();
    } catch (error) {
      setApiState("offline");
      try {
        await recognizeOfflineFace(targetDetection, error.message || "Recognition failed");
      } catch (offlineError) {
        setMessage(offlineError.message || error.message || "Recognition failed");
      }
    } finally {
      recognitionBusyRef.current = false;
    }
  }, [apiFetch, captureFrameBlob, recognizeOfflineFace, syncPendingCheckins]);

  const uploadEnrollmentCapture = useCallback(async (member, targetDetection, captureNumber) => {
    const blob = await captureFrameBlob(targetDetection);
    if (!blob) throw new Error("No camera frame available");

    const body = new FormData();
    body.append("face", blob, `enroll-${captureNumber}.jpg`);
    const result = await apiFetch(`/members/${member.id}/enroll`, { method: "POST", body });
    setEnrollState({ busy: true, captures: captureNumber, member, pending: false });
    return result;
  }, [apiFetch, captureFrameBlob]);

  const autoEnrollPendingFace = useCallback(async (targetDetection) => {
    const pending = pendingEnrollRef.current;
    const targetScore = targetDetection ? getScore(targetDetection) : 0;
    if (!pending || enrollBusyRef.current || apiStateRef.current !== "ready" || targetScore < 0.55) return;

    enrollBusyRef.current = true;
    const nextCapture = pending.captures + 1;
    setEnrollState({ busy: true, captures: pending.captures, member: pending.member, pending: true });

    try {
      await uploadEnrollmentCapture(pending.member, targetDetection, nextCapture);

      if (nextCapture >= ENROLL_TARGET) {
        pendingEnrollRef.current = null;
        setEnrollState({ busy: false, captures: nextCapture, member: pending.member, pending: false });
        setMessage("Enrollment complete");
        await refreshMembers();
        if (apiStateRef.current === "ready") await syncOfflineSnapshot();
      } else {
        pendingEnrollRef.current = { member: pending.member, captures: nextCapture };
        setEnrollState({ busy: false, captures: nextCapture, member: pending.member, pending: true });
        setMessage(`Captured ${nextCapture}/${ENROLL_TARGET}. Keep looking at camera.`);
      }
    } catch (error) {
      setEnrollState({ busy: false, captures: pending.captures, member: pending.member, pending: true });
      setMessage(error.message || "Enrollment capture failed");
    } finally {
      enrollBusyRef.current = false;
    }
  }, [refreshMembers, syncOfflineSnapshot, uploadEnrollmentCapture]);

  const runLoop = useCallback(async () => {
    const detector = detectorRef.current;
    const video = videoRef.current;

    if (!detector || !video || video.readyState < 2) {
      animationRef.current = requestAnimationFrame(runLoop);
      return;
    }

    const now = performance.now();
    if (now - lastDetectionRef.current >= DETECTION_INTERVAL_MS) {
      try {
        const result = detector.detectForVideo(video, now);
        const best = (result.detections || []).sort((a, b) => getScore(b) - getScore(a))[0] || null;
        detectionRef.current = best;
        setDetection(best);
        drawOverlay(best);
        lastDetectionRef.current = now;

        if (best) {
          if (activeScreenRef.current === "enroll" && pendingEnrollRef.current) {
            autoEnrollPendingFace(best);
          } else if (activeScreenRef.current === "verify" && now - lastRecognitionRef.current >= RECOGNITION_INTERVAL_MS) {
            lastRecognitionRef.current = now;
            recognizeCurrentFace(best);
          }
        }
      } catch (error) {
        setMessage(error.message || "Detection failed");
      }
    }

    animationRef.current = requestAnimationFrame(runLoop);
  }, [autoEnrollPendingFace, drawOverlay, recognizeCurrentFace]);

  const stopCameraStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
  }, []);

  const startCamera = useCallback(async (deviceId = selectedCameraId) => {
    setCameraState("loading");
    try {
      stopCameraStream();
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: "user" }),
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;

      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraState("ready");
      setMessage("Camera ready");
      const activeVideoTrack = stream.getVideoTracks()[0];
      if (activeVideoTrack?.getSettings) {
        const activeDeviceId = activeVideoTrack.getSettings().deviceId;
        if (activeDeviceId) setSelectedCameraId(activeDeviceId);
      }
      await refreshCameraDevices();
      if (!animationRef.current) {
        animationRef.current = requestAnimationFrame(runLoop);
      }
    } catch (error) {
      setCameraState("denied");
      setMessage(error.message || "Camera unavailable");
    }
  }, [refreshCameraDevices, runLoop, selectedCameraId, stopCameraStream]);

  const selectCamera = useCallback(async (deviceId) => {
    setSelectedCameraId(deviceId);
    detectionRef.current = null;
    setDetection(null);
    drawOverlay(null);
    await startCamera(deviceId);
  }, [drawOverlay, startCamera]);

  const loadDetector = useCallback(async () => {
    setModelState("loading");
    try {
      const vision = await import("@mediapipe/tasks-vision");
      const fileset = await vision.FilesetResolver.forVisionTasks("/mediapipe/wasm");
      detectorRef.current = await vision.FaceDetector.createFromOptions(fileset, {
        baseOptions: {
          modelAssetPath: "/models/blaze_face_full_range.tflite",
          delegate: "GPU",
        },
        runningMode: "VIDEO",
        minDetectionConfidence: 0.6,
        minSuppressionThreshold: 0.3,
      });
      setModelState("ready");
      setMessage("Detector ready");
    } catch (error) {
      setModelState("error");
      setMessage(error.message || "Detector unavailable");
    }
  }, []);

  const loadOfflineFaceModel = useCallback(async () => {
    setOfflineState((current) => ({ ...current, modelStatus: "loading" }));
    try {
      const ort = await import("onnxruntime-web");
      ort.env.wasm.wasmPaths = "/onnxruntime/wasm/";
      const session = await ort.InferenceSession.create(OFFLINE_FACE_MODEL_PATH, {
        executionProviders: ["webgpu", "wasm"],
        graphOptimizationLevel: "all",
      });

      offlineFaceSessionRef.current = {
        ort,
        session,
        inputName: session.inputNames[0],
        outputName: session.outputNames[0],
      };
      setOfflineState((current) => ({ ...current, modelStatus: "ready" }));
    } catch {
      offlineFaceSessionRef.current = null;
      setOfflineState((current) => ({ ...current, modelStatus: "error" }));
    }
  }, []);

  const registerMember = useCallback(async () => {
    if (!memberName.trim() || apiStateRef.current !== "ready" || enrollBusyRef.current) return;

    const displayName = memberName.trim();
    const memberExternalId = externalId.trim() || null;
    const currentDetection = detectionRef.current;
    const hasUsableFace = currentDetection && getScore(currentDetection) >= 0.55;

    enrollBusyRef.current = true;
    setEnrollState({ busy: true, captures: 0, member: null, pending: !hasUsableFace });
    try {
      let member;
      let captures = 0;

      if (hasUsableFace) {
        const blob = await captureFrameBlob(currentDetection);
        if (!blob) throw new Error("No camera frame available");

        const body = new FormData();
        body.append("displayName", displayName);
        if (memberExternalId) body.append("externalId", memberExternalId);
        body.append("face", blob, "register-face.jpg");

        const result = await apiFetch("/members/enroll", { method: "POST", body });
        member = result.member;
        captures = 1;
        setEnrollState({ busy: true, captures, member, pending: false });

        for (let index = captures + 1; index <= ENROLL_TARGET; index += 1) {
          await new Promise((resolve) => setTimeout(resolve, 450));
          const latestDetection = detectionRef.current;
          if (!latestDetection || getScore(latestDetection) < 0.55) break;
          await uploadEnrollmentCapture(member, latestDetection, index);
          captures = index;
        }

        setMemberName("");
        setExternalId("");
        setEnrollState({ busy: false, captures, member, pending: false });
        setMessage("Enrollment complete");
        await refreshMembers();
        await syncOfflineSnapshot();
      } else {
        member = await apiFetch("/members", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ displayName, externalId: memberExternalId }),
        });

        pendingEnrollRef.current = { member, captures: 0 };
        setMemberName("");
        setExternalId("");
        setEnrollState({ busy: false, captures: 0, member, pending: true });
        setMessage("Member created. Waiting for a detected face to enroll.");
        await refreshMembers();
      }
    } catch (error) {
      setEnrollState({ busy: false, captures: 0, member: null, pending: false });
      setMessage(error.message || "Registration failed");
    } finally {
      enrollBusyRef.current = false;
    }
  }, [apiFetch, captureFrameBlob, externalId, memberName, refreshMembers, syncOfflineSnapshot, uploadEnrollmentCapture]);

  const viewMember = useCallback(async (member) => {
    setMemberActionBusy(true);
    try {
      const detail = await apiFetch(`/members/${member.id}`);
      setSelectedMember(detail);
      setEditingMemberId(null);
      setMessage("Member loaded");
    } catch (error) {
      setMessage(error.message || "Member load failed");
    } finally {
      setMemberActionBusy(false);
    }
  }, [apiFetch]);

  const startEditMember = useCallback((member) => {
    setSelectedMember(member);
    setEditingMemberId(member.id);
    setEditDisplayName(member.displayName || "");
    setEditExternalId(member.externalId || "");
  }, []);

  const cancelEditMember = useCallback(() => {
    setEditingMemberId(null);
    setEditDisplayName("");
    setEditExternalId("");
  }, []);

  const saveMember = useCallback(async () => {
    if (!editingMemberId || !editDisplayName.trim()) return;

    setMemberActionBusy(true);
    try {
      const updated = await apiFetch(`/members/${editingMemberId}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          displayName: editDisplayName.trim(),
          externalId: editExternalId.trim() || null,
        }),
      });
      setSelectedMember(updated);
      setEditingMemberId(null);
      await refreshMembers();
      if (apiStateRef.current === "ready") await syncOfflineSnapshot();
      setMessage("Member updated");
    } catch (error) {
      setMessage(error.message || "Member update failed");
    } finally {
      setMemberActionBusy(false);
    }
  }, [apiFetch, editDisplayName, editExternalId, editingMemberId, refreshMembers, syncOfflineSnapshot]);

  const deleteMember = useCallback(async (member) => {
    if (!window.confirm(`Delete ${member.displayName}?`)) return;

    setMemberActionBusy(true);
    try {
      await apiFetch(`/members/${member.id}`, { method: "DELETE" });
      if (selectedMember?.id === member.id) {
        setSelectedMember(null);
      }
      if (editingMemberId === member.id) {
        cancelEditMember();
      }
      await refreshMembers();
      if (apiStateRef.current === "ready") await syncOfflineSnapshot();
      setMessage("Member deleted");
    } catch (error) {
      setMessage(error.message || "Member delete failed");
    } finally {
      setMemberActionBusy(false);
    }
  }, [apiFetch, cancelEditMember, editingMemberId, refreshMembers, selectedMember?.id, syncOfflineSnapshot]);

  useEffect(() => {
    loadDetector();
    loadOfflineFaceModel();
    loadLocalOfflineSnapshot();
    checkHealth();
    refreshCameraDevices();

    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      stopCameraStream();
      detectorRef.current?.close?.();
    };
  }, [checkHealth, loadDetector, loadLocalOfflineSnapshot, loadOfflineFaceModel, refreshCameraDevices, stopCameraStream]);

  useEffect(() => {
    apiStateRef.current = apiState;
  }, [apiState]);

  useEffect(() => {
    activeScreenRef.current = activeScreen;
    recognitionAcceptedRef.current = activeScreen === "verify" && Boolean(recognition?.accepted);

    if (activeScreen === "verify" && pendingEnrollRef.current) {
      pendingEnrollRef.current = null;
      setEnrollState((current) => ({ ...current, busy: false, pending: false }));
    }
  }, [activeScreen, recognition?.accepted]);

  useEffect(() => {
    if (modelState === "ready" && cameraState === "idle") {
      startCamera();
    }
  }, [cameraState, modelState, startCamera]);

  return (
    <main className="min-h-screen bg-slate-100 text-slate-950">
      <div className="mx-auto flex min-h-screen w-full max-w-7xl flex-col gap-4 px-4 py-4 sm:px-6 lg:px-8">
        <header className="flex flex-col gap-3 border-b border-slate-200 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-11 w-11 items-center justify-center rounded-md bg-slate-950 text-white">
              <Dumbbell aria-hidden className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-xl font-semibold tracking-normal text-slate-950 sm:text-2xl">Gym Check-in Kiosk</h1>
              <p className="text-sm text-slate-600">Face detection on device, recognition on local server</p>
            </div>
          </div>
          <div className="flex flex-wrap gap-2">
            <StatusBadge tone={systemTone} icon={systemTone === "danger" ? CircleAlert : ShieldCheck}>
              {apiState === "ready" ? "API online" : apiState === "offline" ? "API offline" : "API checking"}
            </StatusBadge>
            <StatusBadge tone={modelState === "ready" ? "ready" : modelState === "error" ? "danger" : "warn"} icon={Activity}>
              {modelState === "ready" ? "Detector ready" : modelState === "error" ? "Detector error" : "Detector loading"}
            </StatusBadge>
            <StatusBadge tone={cameraState === "ready" ? "ready" : cameraState === "denied" ? "danger" : "warn"} icon={Camera}>
              {cameraState === "ready" ? "Camera ready" : cameraState === "denied" ? "Camera blocked" : "Camera starting"}
            </StatusBadge>
            <StatusBadge
              tone={offlineState.cacheStatus === "ready" && offlineState.modelStatus === "ready" ? "ready" : offlineState.modelStatus === "error" ? "warn" : "neutral"}
              icon={Database}
            >
              Offline {offlineState.embeddingCount} vectors
            </StatusBadge>
            {offlineState.pendingCount ? (
              <StatusBadge tone="warn" icon={RefreshCw}>
                {offlineState.pendingCount} pending
              </StatusBadge>
            ) : null}
          </div>
        </header>

        <div className="flex flex-col gap-2 rounded-md border border-slate-200 bg-white p-3 shadow-sm sm:flex-row sm:items-center sm:justify-between">
          <label className="flex min-w-0 flex-1 items-center gap-2">
            <Camera aria-hidden className="h-4 w-4 shrink-0 text-slate-500" />
            <select
              className="h-10 min-w-0 flex-1 rounded-md border border-slate-300 bg-white px-3 text-sm text-slate-800 outline-none focus:border-slate-950 disabled:cursor-not-allowed disabled:bg-slate-100"
              disabled={!cameraDevices.length || cameraState === "loading"}
              onChange={(event) => selectCamera(event.target.value)}
              value={selectedCameraId}
            >
              <option value="">{cameraDevices.length ? "Auto camera" : "No camera found"}</option>
              {cameraDevices.map((device, index) => (
                <option key={device.deviceId || index} value={device.deviceId}>
                  {device.label || `Camera ${index + 1}`}
                </option>
              ))}
            </select>
          </label>
          <button
            className="inline-flex h-10 items-center justify-center gap-2 rounded-md border border-slate-200 px-3 text-sm font-medium text-slate-700 hover:bg-slate-50"
            onClick={refreshCameraDevices}
            type="button"
          >
            <RefreshCw aria-hidden className="h-4 w-4" />
            Refresh cameras
          </button>
        </div>

        <nav className="grid grid-cols-2 gap-2 rounded-md border border-slate-200 bg-white p-1 shadow-sm sm:w-[420px]">
          <button
            className={`inline-flex h-10 items-center justify-center gap-2 rounded-md px-3 text-sm font-medium ${
              activeScreen === "enroll" ? "bg-slate-950 text-white" : "text-slate-600 hover:bg-slate-100"
            }`}
            onClick={() => setActiveScreen("enroll")}
            type="button"
          >
            <Plus aria-hidden className="h-4 w-4" />
            Đăng ký khuôn mặt
          </button>
          <button
            className={`inline-flex h-10 items-center justify-center gap-2 rounded-md px-3 text-sm font-medium ${
              activeScreen === "verify" ? "bg-slate-950 text-white" : "text-slate-600 hover:bg-slate-100"
            }`}
            onClick={() => {
              setActiveScreen("verify");
              setRecognition(null);
              setMessage("Verification ready");
            }}
            type="button"
          >
            <UserRound aria-hidden className="h-4 w-4" />
            Xác thực khuôn mặt
          </button>
        </nav>

        <section className="grid flex-1 gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
          <div className="relative min-h-[420px] overflow-hidden rounded-md border border-slate-200 bg-slate-950 shadow-sm">
            <video ref={videoRef} className="h-full min-h-[420px] w-full object-cover" muted playsInline />
            <canvas ref={overlayRef} className="pointer-events-none absolute inset-0 h-full w-full" />
            <canvas ref={cropCanvasRef} className="hidden" />

            <div className="absolute left-4 top-4 flex flex-wrap gap-2">
              <StatusBadge tone={detection ? "ready" : "warn"} icon={detection ? CheckCircle2 : Loader2}>
                {detection ? `Face ${formatPercent(detectionScore)}` : "No face"}
              </StatusBadge>
              {recognitionBusyRef.current ? <StatusBadge tone="warn" icon={Loader2}>Recognizing</StatusBadge> : null}
            </div>

            {cameraState === "denied" || modelState === "error" ? (
              <div className="absolute inset-0 flex items-center justify-center bg-slate-950/80 p-6 text-center text-white">
                <div>
                  <CircleAlert aria-hidden className="mx-auto mb-3 h-8 w-8 text-amber-300" />
                  <p className="text-base font-medium">{message}</p>
                  <button
                    className="mt-4 inline-flex h-10 items-center gap-2 rounded-md bg-white px-4 text-sm font-medium text-slate-950 hover:bg-slate-100"
                    onClick={() => {
                      if (modelState === "error") loadDetector();
                      if (cameraState === "denied") startCamera();
                    }}
                    type="button"
                  >
                    <RefreshCw aria-hidden className="h-4 w-4" />
                    Retry
                  </button>
                </div>
              </div>
            ) : null}
          </div>

          <aside className="flex flex-col gap-4">
            {activeScreen === "verify" ? (
              <section className="rounded-md border border-slate-200 bg-white p-4 shadow-sm">
                <div className="mb-3 flex items-center justify-between">
                  <h2 className="text-sm font-semibold uppercase tracking-[0.08em] text-slate-500">Xác thực</h2>
                  {apiState === "offline" ? <WifiOff aria-hidden className="h-4 w-4 text-rose-500" /> : null}
                </div>

                <div className="flex items-center gap-3">
                  <div className={`flex h-14 w-14 items-center justify-center rounded-md ${primaryMember ? "bg-emerald-100 text-emerald-700" : "bg-slate-100 text-slate-500"}`}>
                    <UserRound aria-hidden className="h-7 w-7" />
                  </div>
                  <div className="min-w-0">
                    <div className="truncate text-xl font-semibold text-slate-950">{primaryMember?.displayName || "Unknown"}</div>
                    <div className="text-sm text-slate-600">
                      {primaryMember ? primaryMember.externalId || primaryMember.id : recognition?.reason || message}
                    </div>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-2">
                  <Metric label="Score" value={recognition?.score != null ? recognition.score.toFixed(3) : "-"} />
                  <Metric label="Threshold" value={recognition?.threshold != null ? recognition.threshold.toFixed(2) : "-"} />
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <Metric label="Second" value={recognition?.secondScore != null ? recognition.secondScore.toFixed(3) : "-"} />
                  <Metric label="Margin" value={recognition?.margin != null ? recognition.margin.toFixed(2) : "-"} />
                </div>
                <div className="mt-2 grid grid-cols-2 gap-2">
                  <Metric label="Mode" value={recognition?.source === "offline_client" ? "Offline" : "Online"} />
                  <Metric label="Pending" value={offlineState.pendingCount} />
                </div>
                <button
                  className="mt-3 inline-flex h-9 w-full items-center justify-center gap-2 rounded-md border border-slate-200 px-3 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  disabled={apiState !== "ready"}
                  onClick={async () => {
                    try {
                      await syncOfflineSnapshot();
                      await syncPendingCheckins();
                    } catch (error) {
                      setMessage(error.message || "Offline sync failed");
                    }
                  }}
                  type="button"
                >
                  <RefreshCw aria-hidden className="h-4 w-4" />
                  Sync offline data
                </button>
              </section>
            ) : (
              <section className="rounded-md border border-slate-200 bg-white p-4 shadow-sm">
                <div className="mb-3 flex items-center gap-2">
                  <Plus aria-hidden className="h-4 w-4 text-slate-500" />
                  <h2 className="text-sm font-semibold uppercase tracking-[0.08em] text-slate-500">Đăng ký</h2>
                </div>
                <div className="space-y-3">
                  <input
                    className="h-10 w-full rounded-md border border-slate-300 px-3 text-sm outline-none focus:border-slate-950"
                    onChange={(event) => setMemberName(event.target.value)}
                    placeholder="Tên hội viên"
                    value={memberName}
                  />
                  <input
                    className="h-10 w-full rounded-md border border-slate-300 px-3 text-sm outline-none focus:border-slate-950"
                    onChange={(event) => setExternalId(event.target.value)}
                    placeholder="Mã hội viên"
                    value={externalId}
                  />
                  <button
                    className="inline-flex h-10 w-full items-center justify-center gap-2 rounded-md bg-slate-950 px-4 text-sm font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300"
                    disabled={!memberName.trim() || enrollState.busy || apiState !== "ready"}
                    onClick={registerMember}
                    type="button"
                  >
                    {enrollState.busy ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <Plus aria-hidden className="h-4 w-4" />}
                    {enrollState.busy ? `Capture ${enrollState.captures}/${ENROLL_TARGET}` : detection ? "Đăng ký với khuôn mặt" : "Tạo hội viên"}
                  </button>
                  {enrollState.pending ? (
                    <p className="text-xs text-amber-700">
                      Waiting for face detection to send enrollment image for {enrollState.member?.displayName}.
                    </p>
                  ) : null}
                </div>
              </section>
            )}

            <section className="rounded-md border border-slate-200 bg-white p-4 shadow-sm">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <UsersRound aria-hidden className="h-4 w-4 text-slate-500" />
                  <h2 className="text-sm font-semibold uppercase tracking-[0.08em] text-slate-500">Members</h2>
                </div>
                <button
                  aria-label="Refresh members"
                  className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-slate-200 text-slate-600 hover:bg-slate-50"
                  onClick={refreshMembers}
                  type="button"
                >
                  <RefreshCw aria-hidden className="h-4 w-4" />
                </button>
              </div>
              <div className="max-h-56 space-y-2 overflow-auto pr-1">
                {members.length ? (
                  members.map((member) => (
                    <div key={member.id} className={`rounded-md border px-3 py-2 ${selectedMember?.id === member.id ? "border-slate-950 bg-slate-50" : "border-slate-200"}`}>
                      <div className="min-w-0">
                        <div className="truncate text-sm font-medium text-slate-950">{member.displayName}</div>
                        <div className="flex items-center justify-between gap-2 text-xs text-slate-500">
                          <span>{member.onlineEmbeddingCount || 0}/{member.offlineEmbeddingCount || 0} vectors</span>
                          <span className="truncate">{member.externalId || "local"}</span>
                        </div>
                      </div>
                      <div className="mt-2 grid grid-cols-3 gap-2">
                        <button
                          aria-label={`View ${member.displayName}`}
                          className="inline-flex h-8 items-center justify-center rounded-md border border-slate-200 text-slate-600 hover:bg-white disabled:opacity-50"
                          disabled={memberActionBusy}
                          onClick={() => viewMember(member)}
                          type="button"
                        >
                          <Eye aria-hidden className="h-4 w-4" />
                        </button>
                        <button
                          aria-label={`Edit ${member.displayName}`}
                          className="inline-flex h-8 items-center justify-center rounded-md border border-slate-200 text-slate-600 hover:bg-white disabled:opacity-50"
                          disabled={memberActionBusy}
                          onClick={() => startEditMember(member)}
                          type="button"
                        >
                          <Pencil aria-hidden className="h-4 w-4" />
                        </button>
                        <button
                          aria-label={`Delete ${member.displayName}`}
                          className="inline-flex h-8 items-center justify-center rounded-md border border-rose-200 text-rose-600 hover:bg-rose-50 disabled:opacity-50"
                          disabled={memberActionBusy}
                          onClick={() => deleteMember(member)}
                          type="button"
                        >
                          <Trash2 aria-hidden className="h-4 w-4" />
                        </button>
                      </div>
                    </div>
                  ))
                ) : (
                  <div className="rounded-md border border-dashed border-slate-300 px-3 py-6 text-center text-sm text-slate-500">
                    No enrolled members
                  </div>
                )}
              </div>
            </section>

            {selectedMember ? (
              <section className="rounded-md border border-slate-200 bg-white p-4 shadow-sm">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <UserRound aria-hidden className="h-4 w-4 text-slate-500" />
                    <h2 className="text-sm font-semibold uppercase tracking-[0.08em] text-slate-500">Member detail</h2>
                  </div>
                  <button
                    aria-label="Close member detail"
                    className="inline-flex h-8 w-8 items-center justify-center rounded-md border border-slate-200 text-slate-600 hover:bg-slate-50"
                    onClick={() => {
                      setSelectedMember(null);
                      cancelEditMember();
                    }}
                    type="button"
                  >
                    <X aria-hidden className="h-4 w-4" />
                  </button>
                </div>

                {editingMemberId === selectedMember.id ? (
                  <div className="space-y-3">
                    <input
                      className="h-10 w-full rounded-md border border-slate-300 px-3 text-sm outline-none focus:border-slate-950"
                      onChange={(event) => setEditDisplayName(event.target.value)}
                      placeholder="Tên hội viên"
                      value={editDisplayName}
                    />
                    <input
                      className="h-10 w-full rounded-md border border-slate-300 px-3 text-sm outline-none focus:border-slate-950"
                      onChange={(event) => setEditExternalId(event.target.value)}
                      placeholder="Mã hội viên"
                      value={editExternalId}
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        className="inline-flex h-10 items-center justify-center gap-2 rounded-md bg-slate-950 px-4 text-sm font-medium text-white hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300"
                        disabled={!editDisplayName.trim() || memberActionBusy}
                        onClick={saveMember}
                        type="button"
                      >
                        {memberActionBusy ? <Loader2 aria-hidden className="h-4 w-4 animate-spin" /> : <Save aria-hidden className="h-4 w-4" />}
                        Save
                      </button>
                      <button
                        className="inline-flex h-10 items-center justify-center gap-2 rounded-md border border-slate-200 px-4 text-sm font-medium text-slate-700 hover:bg-slate-50"
                        onClick={cancelEditMember}
                        type="button"
                      >
                        <X aria-hidden className="h-4 w-4" />
                        Cancel
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="space-y-3">
                    <div>
                      <div className="text-xs font-medium uppercase tracking-[0.08em] text-slate-500">Name</div>
                      <div className="mt-1 truncate text-base font-semibold text-slate-950">{selectedMember.displayName}</div>
                    </div>
                    <div>
                      <div className="text-xs font-medium uppercase tracking-[0.08em] text-slate-500">Member ID</div>
                      <div className="mt-1 truncate text-sm text-slate-700">{selectedMember.externalId || "-"}</div>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <Metric label="Online" value={selectedMember.onlineEmbeddingCount || 0} />
                      <Metric label="Offline" value={selectedMember.offlineEmbeddingCount || 0} />
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <Metric label="Created" value={selectedMember.createdAt ? new Date(selectedMember.createdAt).toLocaleDateString() : "-"} />
                      <Metric label="Total" value={selectedMember.embeddingCount} />
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <button
                        className="inline-flex h-10 items-center justify-center gap-2 rounded-md border border-slate-200 px-4 text-sm font-medium text-slate-700 hover:bg-slate-50"
                        disabled={memberActionBusy}
                        onClick={() => startEditMember(selectedMember)}
                        type="button"
                      >
                        <Pencil aria-hidden className="h-4 w-4" />
                        Edit
                      </button>
                      <button
                        className="inline-flex h-10 items-center justify-center gap-2 rounded-md border border-rose-200 px-4 text-sm font-medium text-rose-700 hover:bg-rose-50 disabled:opacity-50"
                        disabled={memberActionBusy}
                        onClick={() => deleteMember(selectedMember)}
                        type="button"
                      >
                        <Trash2 aria-hidden className="h-4 w-4" />
                        Delete
                      </button>
                    </div>
                  </div>
                )}
              </section>
            ) : null}
          </aside>
        </section>
      </div>
    </main>
  );
}
