const DB_NAME = "gym-face-offline";
const DB_VERSION = 1;
const STORES = {
  members: "members",
  embeddings: "embeddings",
  meta: "meta",
  pendingCheckins: "pendingCheckins",
};

function requestToPromise(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function transactionDone(transaction) {
  return new Promise((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onerror = () => reject(transaction.error);
    transaction.onabort = () => reject(transaction.error);
  });
}

export function openOfflineDb() {
  if (typeof indexedDB === "undefined") {
    return Promise.reject(new Error("IndexedDB unavailable"));
  }

  const request = indexedDB.open(DB_NAME, DB_VERSION);
  request.onupgradeneeded = () => {
    const db = request.result;

    if (!db.objectStoreNames.contains(STORES.members)) {
      db.createObjectStore(STORES.members, { keyPath: "id" });
    }

    if (!db.objectStoreNames.contains(STORES.embeddings)) {
      const store = db.createObjectStore(STORES.embeddings, { keyPath: "id" });
      store.createIndex("memberId", "memberId", { unique: false });
      store.createIndex("modelKey", "modelKey", { unique: false });
    }

    if (!db.objectStoreNames.contains(STORES.meta)) {
      db.createObjectStore(STORES.meta, { keyPath: "key" });
    }

    if (!db.objectStoreNames.contains(STORES.pendingCheckins)) {
      const store = db.createObjectStore(STORES.pendingCheckins, { keyPath: "idempotencyKey" });
      store.createIndex("syncStatus", "syncStatus", { unique: false });
    }
  };

  return requestToPromise(request);
}

export async function replaceOfflineSnapshot(snapshot) {
  const db = await openOfflineDb();
  const transaction = db.transaction([STORES.members, STORES.embeddings, STORES.meta], "readwrite");
  const membersStore = transaction.objectStore(STORES.members);
  const embeddingsStore = transaction.objectStore(STORES.embeddings);
  const metaStore = transaction.objectStore(STORES.meta);

  membersStore.clear();
  embeddingsStore.clear();

  for (const member of snapshot.members || []) {
    membersStore.put(member);
  }

  for (const embedding of snapshot.embeddings || []) {
    embeddingsStore.put({
      ...embedding,
      vector: Array.from(embedding.vector || []),
    });
  }

  metaStore.put({
    key: "snapshot",
    modelKey: snapshot.modelKey,
    modelName: snapshot.modelName,
    threshold: snapshot.threshold,
    margin: snapshot.margin,
    topK: snapshot.topK,
    cooldownSeconds: snapshot.cooldownSeconds,
    syncedAt: snapshot.syncedAt,
  });

  await transactionDone(transaction);
  db.close();
}

export async function loadOfflineSnapshot() {
  const db = await openOfflineDb();
  const transaction = db.transaction([STORES.members, STORES.embeddings, STORES.meta], "readonly");
  const members = await requestToPromise(transaction.objectStore(STORES.members).getAll());
  const embeddings = await requestToPromise(transaction.objectStore(STORES.embeddings).getAll());
  const meta = await requestToPromise(transaction.objectStore(STORES.meta).get("snapshot"));
  await transactionDone(transaction);
  db.close();

  return {
    members,
    embeddings: embeddings.map((embedding) => ({
      ...embedding,
      vector: new Float32Array(embedding.vector || []),
    })),
    meta: meta || null,
  };
}

export async function addPendingCheckin(event) {
  const db = await openOfflineDb();
  const transaction = db.transaction([STORES.pendingCheckins], "readwrite");
  transaction.objectStore(STORES.pendingCheckins).put({
    ...event,
    syncStatus: "pending",
    createdAt: new Date().toISOString(),
  });
  await transactionDone(transaction);
  db.close();
}

export async function listPendingCheckins() {
  const db = await openOfflineDb();
  const transaction = db.transaction([STORES.pendingCheckins], "readonly");
  const events = await requestToPromise(transaction.objectStore(STORES.pendingCheckins).getAll());
  await transactionDone(transaction);
  db.close();
  return events.filter((event) => !event.syncStatus || event.syncStatus === "pending");
}

export async function removePendingCheckins(idempotencyKeys) {
  if (!idempotencyKeys.length) return;

  const db = await openOfflineDb();
  const transaction = db.transaction([STORES.pendingCheckins], "readwrite");
  const store = transaction.objectStore(STORES.pendingCheckins);
  for (const key of idempotencyKeys) {
    store.delete(key);
  }
  await transactionDone(transaction);
  db.close();
}

export async function countPendingCheckins() {
  const events = await listPendingCheckins();
  return events.length;
}
