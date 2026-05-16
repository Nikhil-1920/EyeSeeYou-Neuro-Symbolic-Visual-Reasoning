# pipeline/neuro_symbolic_pipeline.py
#
# NeuroSymbolicPipeline: connects neural detection with symbolic reasoning.
#
# Fixes vs original:
#   • Lazy model loading — does NOT load YOLO at __init__ time (was blocking)
#   • self.current_detections exposed for ablation study scripts
#   • MockModel.device attribute fixed

import os
import sys
import time
import torch
import numpy as np
from PIL import Image

current_dir  = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, project_root)

from neural.config import Config
from neural.attribute_classifier import detect_objects, prepare_image
from symbolic.knowledge_base_builder import KnowledgeBaseBuilder
from symbolic.prolog_reasoner import PrologReasoner
from symbolic.question_parser import QuestionParser


class NeuroSymbolicPipeline:
    """
    End-to-end pipeline:
        Image → YOLO detection → attribute classification
              → Prolog knowledge base → natural-language Q&A
    """

    def __init__(self):
        self.config = Config()
        print(f"[Pipeline] Device: {self.config.DEVICE}")

        # Symbolic components (no heavy dependencies — initialise eagerly)
        self.fact_converter = KnowledgeBaseBuilder(self.config)
        self.prolog_engine  = PrologReasoner()
        self.query_parser   = QuestionParser(self.config)

        # State
        self.current_knowledge_base = None
        self.current_image_path     = None
        self.current_image_size     = None
        self.current_detections     = None   # ← was missing; needed by ablation study

        # Neural model — loaded lazily on first process_image() call
        self._model       = None
        self._model_path  = self._resolve_model_path()
        print(f"[Pipeline] Model will be loaded from: {self._model_path}")
        print("[Pipeline] Initialised successfully (model loads on first image).")

    # ─────────────────────────────────────────────────────────────────────
    def _resolve_model_path(self):
        """Pick the best available model weights."""
        candidates = [
            os.path.join(project_root, "models", "weights", "best.pt"),
            os.path.join(project_root, "models", "weights", "detector_best.pt"),
            os.path.join(project_root, "models", "weights", "yolov8n.pt"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        # Final fallback: let ultralytics auto-download yolov8n.pt
        return "yolov8n.pt"

    def _get_model(self):
        """Lazy-load the neural model on first call."""
        if self._model is None:
            self._model = self._load_model(self._model_path)
            print(f"[Pipeline] Model loaded: {self._model_path}")
        return self._model

    def _load_model(self, model_path):
        """Load YOLO model with graceful fallback."""
        try:
            from ultralytics import YOLO

            if os.path.exists(model_path):
                print(f"[Pipeline] Loading weights from {model_path}")
                return YOLO(model_path)

            # Check for alternate best.pt
            alt = os.path.join(os.path.dirname(model_path), "best.pt")
            if os.path.exists(alt):
                print(f"[Pipeline] Loading weights from {alt}")
                return YOLO(alt)

            # Use small generic model as demo fallback
            print("[Pipeline] No CLEVR-trained weights found — using yolov8n.pt (COCO).")
            return YOLO("yolov8n.pt")

        except Exception as e:
            print(f"[Pipeline] Model load error: {e}. Using MockModel.")
            return MockModel()

    # ─────────────────────────────────────────────────────────────────────
    def process_image(self, image_path, visualize=False, threshold=0.01):
        """
        Run detection + knowledge-base construction for one image.

        Returns a dict with keys:
            detections, image_size, processing_time
            (or 'error' on failure)
        """
        t0 = time.time()
        self.current_image_path = image_path

        # Load image
        try:
            image           = Image.open(image_path).convert("RGB")
            image_np        = np.array(image)
            self.current_image_size = image.size
        except Exception as e:
            return {"error": f"Failed to load image: {e}",
                    "processing_time": time.time() - t0}

        # Detect objects
        try:
            model      = self._get_model()
            detections = detect_objects(model, image_path, image_np, threshold)
            self.current_detections = detections          # ← stored here
            print(f"[Pipeline] Detected {len(detections['boxes'])} objects.")
        except Exception as e:
            return {"error": f"Detection failed: {e}",
                    "processing_time": time.time() - t0}

        # Build Prolog knowledge base
        try:
            kb = self.fact_converter.generate_knowledge_base(
                detections,
                self.current_image_size[0],
                self.current_image_size[1],
                threshold,
            )
            self.current_knowledge_base = kb
            self.prolog_engine.load_knowledge_base(kb)
        except Exception as e:
            return {
                "error": f"Knowledge base generation failed: {e}",
                "detections": detections,
                "image_size": self.current_image_size,
                "processing_time": time.time() - t0,
            }

        return {
            "detections":       detections,
            "image_size":       self.current_image_size,
            "processing_time":  time.time() - t0,
        }

    # ─────────────────────────────────────────────────────────────────────
    def answer_question(self, question):
        """Parse a natural-language question and answer it via Prolog."""
        if self.current_knowledge_base is None:
            return {
                "answer": "No image processed yet.",
                "parsed_query": {"type": "unknown", "params": {}},
            }

        try:
            parsed  = self.query_parser.parse_question(question)
            answer  = self.prolog_engine.answer_question(
                parsed["type"], parsed["params"]
            )
            return {"answer": answer, "parsed_query": parsed}
        except Exception as e:
            return {"answer": f"Error: {e}", "parsed_query": {"type": "unknown", "params": {}}}

    # ─────────────────────────────────────────────────────────────────────
    def explain_reasoning(self, question):
        """Return step-by-step reasoning for a question."""
        if self.current_knowledge_base is None:
            return {"error": "No image processed yet.", "question": question}

        parsed     = self.query_parser.parse_question(question)
        query_type = parsed["type"]
        params     = parsed["params"]

        explanation = {"question": question, "query_type": query_type, "steps": []}

        if query_type == "count":
            explanation["steps"].append({
                "description": "Total objects in scene",
                "count": self.prolog_engine.count_solutions("object(X)"),
            })
            constraints = [
                f"{a}(X, {params[a]})"
                for a in ("color", "shape", "material", "size") if a in params
            ]
            if constraints:
                q = "object(X), " + ", ".join(constraints)
                explanation["steps"].append({
                    "description": f"After filtering: {', '.join(constraints)}",
                    "count": self.prolog_engine.count_solutions(q),
                })

        elif query_type in ("exist", "query_attribute", "chain_reasoning", "between"):
            answer = self.prolog_engine.answer_question(query_type, params)
            explanation["steps"].append({"description": "Prolog result", "answer": answer})

        return explanation


# ─────────────────────────────────────────────────────────────────────────────
class MockModel:
    """Fallback stub when YOLO cannot be loaded."""

    name   = "MockModel"
    device = "cpu"

    def __call__(self, *a, **kw):
        return self.predict(*a, **kw)

    def predict(self, *a, **kw):
        class _Boxes:
            xyxy = torch.tensor([[80., 80., 200., 200.],
                                 [280., 120., 400., 320.]], dtype=torch.float32)
            conf = torch.tensor([0.91, 0.82])
            cls  = torch.zeros(2)

        class _Result:
            boxes = _Boxes()
            def __getitem__(self, i):
                return self

        return [_Result()]