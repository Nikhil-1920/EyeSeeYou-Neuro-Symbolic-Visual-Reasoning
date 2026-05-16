# server/app.py
#
# Flask REST API for the EyeSeeYou neuro-symbolic visual reasoning system.
#
# Endpoints: /predict  /query  /explain  /history  /clear_history  /health

from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import io
import os
import sys
import datetime

current_dir  = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)           # one level up from server/
sys.path.insert(0, project_root)

try:
    from pipeline.neuro_symbolic_pipeline import NeuroSymbolicPipeline
    from neural.config  import Config
    PIPELINE_AVAILABLE = True
except ImportError as e:
    print(f"[app] Import warning: {e}")
    PIPELINE_AVAILABLE = False

from mock_detection import yolo_object_detection, mock_object_detection
from mock_query     import mock_query_processing

app = Flask(__name__)
CORS(app)

UPLOADS_DIR = os.path.join(current_dir, "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

# In-memory query history (persists for the lifetime of the process)
_query_history = []

# ── Lazy pipeline singleton ───────────────────────────────────────────────────
_pipeline = None
_config   = None

def get_pipeline():
    global _pipeline, _config
    if _pipeline is None and PIPELINE_AVAILABLE:
        print("[app] Initialising NeuroSymbolicPipeline (first request)...")
        try:
            _pipeline = NeuroSymbolicPipeline()
            _config   = Config()
            print("[app] Pipeline ready.")
        except Exception as e:
            print(f"[app] Pipeline init error: {e}. Will use mock fallback.")
            _pipeline = None
    return _pipeline, _config


# ═══════════════════════════════════════════════════════════════════════════════
# /predict  — Upload an image, run detection
# ═══════════════════════════════════════════════════════════════════════════════
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file      = request.files["image"]
    img_bytes = file.read()
    img       = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    image_path = os.path.join(UPLOADS_DIR, "last_uploaded.jpg")
    img.save(image_path)

    confidence_threshold = float(
        request.form.get("confidence_threshold")
        or (request.json or {}).get("confidence_threshold", 0.02)
    )

    pipeline, config = get_pipeline()

    # ── Real pipeline ─────────────────────────────────────────────────────
    if pipeline is not None:
        try:
            results    = pipeline.process_image(
                image_path, visualize=False, threshold=confidence_threshold
            )
            objects    = []
            detections = results.get("detections", {})
            boxes      = detections.get("boxes")

            if boxes is not None and len(boxes) > 0:
                boxes_np  = boxes.cpu().numpy()
                scores_np = detections["scores"].cpu().numpy()

                for i, (box, score) in enumerate(zip(boxes_np, scores_np)):
                    if score < confidence_threshold:
                        continue

                    x, y, x2, y2 = map(int, box)
                    w = x2 - x;  h = y2 - y

                    # Extract attributes (config already initialised once)
                    color = shape = material = size = "unknown"
                    if config:
                        if "colors"    in detections and i < len(detections["colors"]):
                            color    = config.COLORS[detections["colors"][i].item()]
                        if "shapes"    in detections and i < len(detections["shapes"]):
                            shape    = config.SHAPES[detections["shapes"][i].item()]
                        if "materials" in detections and i < len(detections["materials"]):
                            material = config.MATERIALS[detections["materials"][i].item()]
                        if "sizes"     in detections and i < len(detections["sizes"]):
                            size     = config.SIZES[detections["sizes"][i].item()]
                        else:
                            img_w, img_h = results.get("image_size", (480, 320))
                            size = "large" if w * h > img_w * img_h / 16 else "small"

                    objects.append({
                        "id":          f"obj{i + 1}",
                        "label":       shape.capitalize(),
                        "confidence":  round(float(score), 4),
                        "boundingBox": {"x": x, "y": y, "width": w, "height": h},
                        "attributes":  {
                            "color":    color,
                            "shape":    shape,
                            "size":     size,
                            "material": material,
                        },
                    })

            return jsonify({
                "objects":        objects,
                "processingTime": round(results.get("processing_time", 0), 3),
            })

        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[app] Pipeline error: {e} — falling back to mock.")

    # ── Mock fallback ─────────────────────────────────────────────────────
    objects = mock_object_detection(img)
    return jsonify({"objects": objects, "processingTime": 0, "source": "mock"})


# ═══════════════════════════════════════════════════════════════════════════════
# /query  — Answer a natural language question
# ═══════════════════════════════════════════════════════════════════════════════
@app.route("/query", methods=["POST"])
def query():
    data        = request.get_json() or {}
    query_text  = data.get("query", "")
    detected    = data.get("objects", [])

    pipeline, _ = get_pipeline()

    if pipeline is not None:
        try:
            result_data = pipeline.answer_question(query_text)
            raw_answer  = result_data["answer"]
            parsed      = result_data.get("parsed_query", {})

            # Format the answer into human-readable text
            if isinstance(raw_answer, bool):
                answer = "Yes." if raw_answer else "No."
            elif isinstance(raw_answer, int):
                q_type = parsed.get("type", "")
                if q_type == "count":
                    n = raw_answer
                    answer = f"There {'is' if n == 1 else 'are'} {n} object{'s' if n != 1 else ''}."
                else:
                    answer = str(raw_answer)
            elif isinstance(raw_answer, list):
                attr = parsed.get("params", {}).get("attribute", "property")
                # De-duplicate while preserving order
                seen = []; unique = []
                for v in raw_answer:
                    if v not in seen:
                        seen.append(v); unique.append(v)
                if len(unique) == 1:
                    answer = f"The {attr} is {unique[0]}."
                elif len(unique) > 1:
                    # Multiple different values — report the first (most confident)
                    answer = f"The {attr} is {unique[0]}."
                else:
                    answer = "I could not determine the answer from the scene."
            else:
                answer = str(raw_answer)

            result = {
                "query":     query_text,
                "answer":    answer,
                "reasoning": parsed,
                "timestamp": datetime.datetime.now().isoformat(),
            }
            _query_history.insert(0, result)
            return jsonify(result)

        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[app] Query error: {e}")

    # Mock fallback
    answer = mock_query_processing(query_text, detected)
    result = {
        "query":     query_text,
        "answer":    answer,
        "timestamp": datetime.datetime.now().isoformat(),
        "source":    "mock",
    }
    _query_history.insert(0, result)
    return jsonify(result)


# ═══════════════════════════════════════════════════════════════════════════════
# /explain  — Step-by-step reasoning explanation
# ═══════════════════════════════════════════════════════════════════════════════
@app.route("/explain", methods=["POST"])
def explain():
    data       = request.get_json() or {}
    query_text = data.get("query", "")
    pipeline, _ = get_pipeline()

    if pipeline is None:
        return jsonify({"error": "Pipeline not available"}), 503

    try:
        explanation = pipeline.explain_reasoning(query_text)
        return jsonify(explanation)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════════════════════
# History
# ═══════════════════════════════════════════════════════════════════════════════
@app.route("/history", methods=["GET"])
def history():
    return jsonify(_query_history)


@app.route("/clear_history", methods=["POST"])
def clear_history():
    _query_history.clear()
    return jsonify({"status": "cleared"})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "pipeline_available": PIPELINE_AVAILABLE})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8081))
    print(f"[app] Starting on port {port} ...")
    app.run(host="0.0.0.0", port=port, debug=True)