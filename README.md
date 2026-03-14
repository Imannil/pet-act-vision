## PetActVision

PetActVision is an end-to-end ML engineering project that recognizes pet activities from short video clips.

It includes:
- dataset preparation + video preprocessing
- frame-sequence feature extraction
- CNN (ResNet) + temporal modeling (LSTM/GRU) video classifier
- training + evaluation (metrics + confusion matrix)
- inference module + FastAPI API
- Next.js + Tailwind web UI (upload video, view prediction, probabilities, and extracted frames)
- Docker + docker-compose for running the full stack

### Activities (classes)

- sleeping
- eating
- walking
- running
- playing
- scratching
- grooming

### ML architecture

- **Frame encoder**: Pretrained ResNet18 or ResNet34 (torchvision), one feature vector per frame.
- **Temporal model**: LSTM or GRU over the sequence of frame features.
- **Classifier**: Fully connected layers + softmax for activity labels.

Pipeline: video → extract 16 frames (fixed interval, 224×224) → normalize (ImageNet mean/std) → CNN → LSTM/GRU → FC → activity class.

### Repository structure

```
petactvision/
  data/
    raw/           # data/raw/<class>/*.mp4
    processed/     # .npz frame sequences + manifest.csv
  notebooks/
  models/          # pet_activity_model.pt, label_map.json, confusion_matrix.png
  src/
    data/
      download_dataset.py
      preprocess_video.py
      dataset.py    # PetVideoDataset, load_manifest
    features/
      extract_frames.py
    models/
      video_model.py
      train_model.py
      evaluate_model.py
    inference/
      predict.py
    api/
      main.py
  frontend/        # Next.js + TypeScript + Tailwind
  configs/
    training_config.yaml
  tests/
  requirements.txt
  Dockerfile
  docker-compose.yml
```

### Dataset format

Expected layout:

```
data/raw/<activity_class>/*.mp4
```

Example:

```
data/raw/sleeping/*.mp4
data/raw/eating/*.mp4
data/raw/playing/*.mp4
```

### Quickstart (local)

1) Create env and install Python deps:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Put videos under `data/raw/<class>/`.

3) Preprocess videos into fixed-length frame sequences:

```bash
python -m src.data.preprocess_video --config configs/training_config.yaml
```

4) Train:

```bash
python -m src.models.train_model --config configs/training_config.yaml
```

5) Evaluate:

```bash
python -m src.models.evaluate_model --config configs/training_config.yaml
```

6) Run API (from repo root so `configs/` and `models/` are found):

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

7) Run frontend (dev):

```bash
cd frontend
npm install
npm run dev
```

### Inference API usage

- **GET /health** — Returns `{ "status": "ok", "model_loaded": true }` when the model is loaded.
- **POST /predict** — Form field `video`: upload a video file (.mp4, .avi, .mov, .webm). Response:
  - `prediction`: predicted activity label
  - `confidence`: score for that class
  - `probabilities`: per-class probabilities
  - `frames_base64`: JPEG base64 of extracted frames (for preview)
  - `explanation`: short text describing the prediction

CLI inference:

```bash
python -m src.inference.predict path/to/video.mp4 --config configs/training_config.yaml
```

### Tests

From repo root (with venv activated):

```bash
pip install -r requirements.txt
pytest tests/ -v
```

Unit tests cover dataset loading (`tests/test_dataset.py`) and inference shape/keys (`tests/test_inference.py`).

### Docker

Run API + frontend:

```bash
docker-compose up --build
```

- API: `http://localhost:8000` (docs: `http://localhost:8000/docs`)
- Web: `http://localhost:3000`

Mount `data/` and `models/` so you can use existing processed data and trained model. Train and preprocess locally or inside the API container as needed.

