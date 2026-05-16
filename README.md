# EyeSeeYou — Neuro-Symbolic Visual Reasoning

> Upload a CLEVR scene image → detect objects with **YOLOv8** → reason with **SWI-Prolog** → answer natural language questions.

---

## Architecture

```
Image ──► YOLOv8 Detector ──► Attribute Classifier (HSV)
                                        │
                                        ▼
                             Knowledge Base Builder (Prolog facts)
                                        │
                                        ▼
                 Question Parser ──► Prolog Reasoner ──► Answer
```

---

## Project Structure

```
project-eyeseeyou/
│
├── neural/                          # Neural detection module
│   ├── config.py                    # CLEVR attribute vocabularies + training config
│   ├── detector.py                  # YOLOv8 wrapper (CLEVRObjectDetector)
│   ├── attribute_classifier.py      # HSV-based color/shape/material classification
│   ├── trainer.py                   # Training entry point
│   └── data_loader.py               # CLEVR dataset loading utilities
│
├── symbolic/                        # Symbolic reasoning module
│   ├── knowledge_base_builder.py    # Converts detections → Prolog facts
│   ├── prolog_reasoner.py           # SWI-Prolog interface (pyswip)
│   └── question_parser.py           # Natural language → structured query
│
├── pipeline/                        # Integration layer
│   └── neuro_symbolic_pipeline.py   # End-to-end orchestrator
│
├── server/                          # Flask REST API
│   ├── app.py                       # API server (port 8081)
│   ├── mock_detection.py            # Mock YOLO detection fallback
│   ├── mock_query.py                # Mock query processing fallback
│   └── uploads/                     # Temporary uploaded image storage
│
├── frontend/                        # React + Vite web UI
│   └── src/
│       ├── App.jsx
│       └── components/
│           ├── AppHeader.jsx        # Top navigation bar
│           ├── ImageUpload.jsx      # Drag-and-drop image uploader
│           ├── SceneViewer.jsx      # Image + bounding box canvas overlay
│           ├── QuestionInput.jsx    # Natural language query input
│           ├── ReasoningAnswer.jsx  # Answer display with reasoning trace
│           └── QueryHistory.jsx     # Query history sidebar
│
├── data/
│   ├── clevr.yaml                   # YOLO dataset configuration
│   ├── prepare_yolo_dataset.py      # CLEVR JSON → YOLO label converter
│   └── preprocessing/
│       └── subsample_clevr.py       # CLEVR dataset subsetter
│
├── models/
│   └── weights/                     # Trained model weights (.pt files)
│
├── evaluation/
│   └── ablation_study.py            # Neuro-symbolic vs neural-only comparison
│
├── notebooks/
│   └── exploration.ipynb            # Exploratory analysis
│
├── tests/
│   ├── fixtures/
│   │   ├── synthetic_scene.py       # Generates known test image
│   │   └── test_scene.png           # Pre-generated test scene
│   ├── test_knowledge_base_builder.py
│   └── test_question_parser.py
│
├── README.md
└── requirements.txt
```

---

## Quick Start

### 1. Prerequisites

```bash
# SWI-Prolog (required for symbolic reasoning)
brew install swi-prolog

# Python dependencies
pip install -r requirements.txt
```

### 2. Run the API server

```bash
cd server
python3 app.py
# → http://localhost:8081/health
```

### 3. Run the frontend

```bash
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/predict` | POST | Upload image, run YOLO + attribute detection |
| `/query` | POST | Answer a natural language question |
| `/explain` | POST | Step-by-step Prolog reasoning trace |
| `/history` | GET | Recent query history |
| `/health` | GET | Server + pipeline status |

---

## Training (Optional — GPU Required)

```bash
# 1. Download CLEVR (~18 GB) from:
#    https://cs.stanford.edu/people/jcjohns/clevr/

# 2. Subsample to 7500 images
python3 data/preprocessing/subsample_clevr.py \
  --source CLEVR_v1.0 --dest data/processed --samples 7500

# 3. Convert to YOLO format
python3 data/prepare_yolo_dataset.py

# 4. Train
python3 neural/trainer.py --epochs 100
# Weights saved to models/weights/best.pt
```

---

## Run Tests

```bash
python3 -m pytest tests/ -v
# Expected: 25 passed
```

---

## Notes

- **Without CLEVR training** — uses `yolov8n.pt` (COCO pretrained). Attribute classification via HSV analysis still works.
- **With SWI-Prolog** — full symbolic reasoning enabled. Without it, the system falls back to mock responses gracefully.
- **Ablation evaluation** — `python3 evaluation/ablation_study.py --images <dir> --test_type ablation`
