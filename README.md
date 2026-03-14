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

### Repository structure

```
petactvision/
  data/
    raw/
    processed/
  notebooks/
  models/
  src/
    data/
      download_dataset.py
      preprocess_video.py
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
  frontend/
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

6) Run API:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

7) Run frontend (dev):

```bash
cd frontend
npm install
npm run dev
```

### Docker

Run everything:

```bash
docker-compose up --build
```

Then open:
- API: `http://localhost:8000/docs`
- Web: `http://localhost:3000`

