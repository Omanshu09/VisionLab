# VisionLab

VisionLab is a private, in-memory image studio for COCO object detection and instance segmentation. The backend uses the pretrained Ultralytics YOLO11n-seg model; it does not train or fine-tune weights. Results include one mask, box, class and confidence per detected object.

## Local setup

Requirements: Node.js 20+ and Python 3.11+.

```sh
cd frontend
npm install
npm run dev
```

In another terminal:

```sh
cd backend
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The first backend start downloads the official `yolo11n-seg.pt` weights into the runtime cache. Internet access is required for that initial download. Set `VITE_API_URL` in `frontend/.env.local` to override the local fallback (`http://localhost:8000`).

## Deploy

Deploy `frontend` as a Vercel project with the root directory set to `frontend`; Vercel uses `npm run build` and `dist`. Set `VITE_API_URL` to the public Render backend URL.

Deploy the repository as a Render Web Service using `render.yaml`. The backend uses one Uvicorn worker, a bounded request size, and a reduced 512-pixel inference input to limit memory. Render Free has 512 MB RAM; this Python/PyTorch model stack may exceed that limit on some runtime images. Verify startup and peak memory on the selected Render instance before relying on it. PyTorch is used because ONNX Runtime was not benchmarked for this project environment.

Set `CORS_ORIGINS` on Render to a comma-separated list of allowed frontend origins. No uploaded image is written to disk or retained after its request.

## API

- `GET /api/health` reports process liveness.
- `GET /api/ready` reports model readiness and the model identity.
- `POST /api/segment` accepts one multipart `file` and returns JSON. `image` contains original dimensions and a base64 PNG preview. Each `objects[]` item contains a stable response-local `id`, COCO `class_id`, `label`, `confidence`, pixel-space `bbox` (`x`, `y`, `width`, `height`) and a base64-encoded, full-image, one-bit PNG `mask`.

The preview and masks allow the browser to composite or export transparent PNGs without sending image data to an external service.

## Limits and checks

Accepted inputs are JPEG, PNG and WebP up to 10 MiB and 24 megapixels. The backend downsizes images to at most 512 pixels on their longest side before inference and returns up to 16 instances per image to bound CPU mask memory. It checks the loaded weights against the official ordered 80-class COCO mapping before becoming ready.

Run `npm run build` in `frontend`. Backend checks require Python 3.11, the packages in `backend/requirements.txt`, network access for first-time weight retrieval, and a test image. No deployment credentials are included.

For backend tests, install `backend/requirements-dev.txt` and run `pytest` from `backend`. The real pretrained model smoke test is opt-in: run `pytest -m integration -o addopts=''`; it downloads the official sample bus image and YOLO11n-seg weights, then checks the COCO mapping, distinct masks, CPU timing, and process memory.
