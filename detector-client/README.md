# Gym Face Check-in Client

Next.js kiosk UI for local face detection and gym member check-in.

## Setup

```bash
npm install
npm run sync:mediapipe-assets
```

The asset sync copies MediaPipe WASM files from `node_modules` and downloads the BlazeFace detector model into `public/`, so the app can run from local assets after setup.

## Run

```bash
NEXT_PUBLIC_API_BASE_URL=http://localhost:8000 npm run dev
```

Open `http://localhost:3000`.
