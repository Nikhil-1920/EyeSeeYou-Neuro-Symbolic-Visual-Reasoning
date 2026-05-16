# evaluation/ablation_studies.py   (was: abalation_studies.py — filename typo fixed)
#
# Fixed vs original:
#   • pipeline.load_model() → doesn't exist; model loads lazily in pipeline.__init__
#   • pipeline.run_multi_step_chain_test() → removed (never existed)
#   • pipeline.current_detections → now exists (added to pipeline.py in Phase 5)
#   • Uses pipeline.process_image() return value properly

import os
import sys
import argparse
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline.neuro_symbolic_pipeline import NeuroSymbolicPipeline
from neural.config  import Config


# ─────────────────────────────────────────────────────────────────────────────
def run_complex_visual_chain_test(model_path, image_dir, output_dir=None):
    """Evaluate multi-hop spatial chain-reasoning capabilities."""

    pipeline = NeuroSymbolicPipeline()
    # Model is now lazy-loaded; override path if custom weights provided
    if model_path and os.path.exists(model_path):
        pipeline._model_path = model_path
        pipeline._model      = None  # reset so lazy load picks up new path

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    test_scenarios = [
        {
            "name": "multi_hop_spatial_reasoning",
            "description": "Tests multi-step spatial relationship chains",
            "questions": [
                "What is to the left of the red sphere?",
                "How many objects are behind the blue cube?",
                "What is the color of the object that is to the right of the blue cube?",
                "How many objects are to the left of the object behind the red sphere?",
                "What is the shape of the object to the right of the largest object?",
                "Is there an object in front of the object to the left of the blue object?",
            ],
        },
        {
            "name": "multi_condition_filtering",
            "description": "Attribute + spatial condition filtering",
            "questions": [
                "How many red objects are there?",
                "Are there any metal cubes?",
                "How many blue objects are to the left of the red sphere?",
                "Is there a metal object behind the largest object?",
                "How many objects are both to the left of the blue sphere and behind the red cube?",
            ],
        },
        {
            "name": "between_reasoning",
            "description": "Objects between reference objects",
            "questions": [
                "Is there anything between the red cube and the blue sphere?",
                "How many objects are between the leftmost and rightmost objects?",
                "How many red objects are between the blue cube and the green sphere?",
            ],
        },
    ]

    image_files = sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )

    results = {
        "model_path": model_path,
        "test_date":  time.strftime("%Y-%m-%d %H:%M:%S"),
        "scenarios":  [],
    }

    for scenario in test_scenarios:
        print(f"\n─── Scenario: {scenario['name']} ───")
        scenario_results = {
            "name":        scenario["name"],
            "description": scenario["description"],
            "images":      [],
        }

        for image_file in tqdm(image_files[:3], desc="Images"):
            image_path   = os.path.join(image_dir, image_file)
            image_result = {"image_file": image_file, "questions": []}

            try:
                pipeline.process_image(image_path, visualize=False)
                for question in scenario["questions"]:
                    t0     = time.time()
                    ans    = pipeline.answer_question(question)
                    dt     = time.time() - t0
                    print(f"  Q: {question}")
                    print(f"  A: {ans['answer']}  ({dt*1000:.0f} ms)")
                    image_result["questions"].append({
                        "question":        question,
                        "answer":          ans["answer"],
                        "processing_time": dt,
                    })
            except Exception as e:
                print(f"  Error on {image_file}: {e}")

            scenario_results["images"].append(image_result)
        results["scenarios"].append(scenario_results)

    _compute_and_display_stats(results)

    if output_dir:
        out = os.path.join(output_dir, "chain_reasoning_results.json")
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {out}")

    _visualize_results(results, output_dir)
    return results


# ─────────────────────────────────────────────────────────────────────────────
def run_ablation_study(model_path, image_dir, output_dir=None):
    """Compare neuro-symbolic pipeline vs neural-only heuristic baseline."""

    ns_pipeline = NeuroSymbolicPipeline()
    if model_path and os.path.exists(model_path):
        ns_pipeline._model_path = model_path
        ns_pipeline._model      = None

    test_questions = [
        # Simple
        "How many objects are there in the scene?",
        "Is there a red object?",
        # Medium
        "How many objects are to the left of the red cube?",
        "What color is the object closest to the camera?",
        # Complex
        "What is the color of the object that is to the right of the small cube and behind the red sphere?",
        "How many objects are both to the left of a blue object and behind a small object?",
    ]

    image_files = sorted(
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    )[:5]

    ns_results   = []
    no_results   = []

    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)

        # ── Neuro-symbolic ─────────────────────────────────────────────
        print(f"\n[NS] {image_file}")
        try:
            ns_pipeline.process_image(image_path, visualize=False)
            for q in test_questions:
                t0  = time.time()
                ans = ns_pipeline.answer_question(q)
                dt  = time.time() - t0
                ns_results.append({
                    "image": image_file, "question": q,
                    "answer": ans["answer"], "processing_time": dt,
                })
                print(f"  Q: {q}\n  A: {ans['answer']}  ({dt*1000:.0f} ms)")
        except Exception as e:
            print(f"  Error: {e}")

        # ── Neural-only baseline ───────────────────────────────────────
        print(f"\n[NO] {image_file}")
        try:
            ns_pipeline.process_image(image_path, visualize=False)
            for q in test_questions:
                t0  = time.time()
                ans = _neural_only_heuristic(ns_pipeline.current_detections, q)
                dt  = time.time() - t0
                no_results.append({
                    "image": image_file, "question": q,
                    "answer": ans, "processing_time": dt,
                })
                print(f"  Q: {q}\n  A: {ans}  ({dt*1000:.0f} ms)")
        except Exception as e:
            print(f"  Error: {e}")

    _compare_approaches(ns_results, no_results, output_dir)
    return ns_results, no_results


# ─────────────────────────────────────────────────────────────────────────────
def _neural_only_heuristic(detections, question):
    """Minimal heuristic baseline using only raw detection counts."""
    if detections is None:
        return "No detections available"
    q = question.lower()
    n = len(detections.get("boxes", []))
    if "how many" in q:
        return n
    if "is there" in q:
        return n > 0
    if "what color" in q:
        return "unknown (neural-only)"
    if any(w in q for w in ("right of", "left of", "behind", "in front")):
        return "Cannot determine spatial relation (neural-only)"
    return f"Cannot determine (neural-only)"


# ─────────────────────────────────────────────────────────────────────────────
def _compute_and_display_stats(results):
    print("\n═══ RESULTS SUMMARY ═══")
    all_times = []
    for sc in results["scenarios"]:
        total = answered = 0
        for img in sc["images"]:
            for q in img["questions"]:
                total += 1
                if q["answer"] is not None:
                    answered += 1
                    all_times.append(q["processing_time"])
        rate = answered / max(1, total)
        print(f"  {sc['name']}: {answered}/{total} answered ({rate:.0%})")
    if all_times:
        print(f"  Avg latency: {np.mean(all_times)*1000:.0f} ms")


def _visualize_results(results, output_dir=None):
    names  = [s["name"] for s in results["scenarios"]]
    rates  = []
    times_ = []
    for sc in results["scenarios"]:
        total = answered = 0
        ts = []
        for img in sc["images"]:
            for q in img["questions"]:
                total += 1
                if q["answer"] is not None:
                    answered += 1; ts.append(q["processing_time"])
        rates.append(answered / max(1, total))
        times_.append(np.mean(ts) if ts else 0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(names, rates, color="#7c3aed", alpha=0.85)
    axes[0].set_ylim(0, 1); axes[0].set_ylabel("Success Rate")
    axes[0].set_title("Success Rate by Scenario")
    axes[0].tick_params(axis="x", rotation=25)

    axes[1].bar(names, [t*1000 for t in times_], color="#06b6d4", alpha=0.85)
    axes[1].set_ylabel("Avg Time (ms)")
    axes[1].set_title("Processing Time by Scenario")
    axes[1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    if output_dir:
        plt.savefig(os.path.join(output_dir, "results.png"), dpi=150)
    plt.show()


def _compare_approaches(ns, no, output_dir=None):
    complexity = {
        "simple":  [
            "How many objects are there in the scene?",
            "Is there a red object?",
        ],
        "medium":  [
            "How many objects are to the left of the red cube?",
            "What color is the object closest to the camera?",
        ],
        "complex": [
            "What is the color of the object that is to the right of the small cube and behind the red sphere?",
            "How many objects are both to the left of a blue object and behind a small object?",
        ],
    }

    def success_rate(results, questions):
        valid = [r for r in results if r["question"] in questions
                 and r["answer"] is not None
                 and "Cannot" not in str(r["answer"])
                 and "unknown" not in str(r["answer"]).lower()]
        total = [r for r in results if r["question"] in questions]
        return len(valid) / max(1, len(total))

    print("\n═══ APPROACH COMPARISON ═══")
    for level, qs in complexity.items():
        ns_r = success_rate(ns, qs); no_r = success_rate(no, qs)
        print(f"  {level.upper()}: NS={ns_r:.0%}  |  Neural-only={no_r:.0%}")

    if output_dir:
        fig, ax = plt.subplots(figsize=(8, 5))
        levels  = list(complexity.keys())
        x       = np.arange(len(levels))
        ns_rates = [success_rate(ns, complexity[l]) for l in levels]
        no_rates = [success_rate(no, complexity[l]) for l in levels]
        ax.bar(x - 0.2, ns_rates, 0.38, label="Neuro-Symbolic", color="#7c3aed")
        ax.bar(x + 0.2, no_rates, 0.38, label="Neural-Only",    color="#06b6d4")
        ax.set_xticks(x); ax.set_xticklabels([l.capitalize() for l in levels])
        ax.set_ylim(0, 1.05); ax.set_ylabel("Success Rate")
        ax.set_title("Ablation Study: NS vs Neural-Only")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "ablation_comparison.png"), dpi=150)
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EyeSeeYou Evaluation")
    parser.add_argument("--model",     default=None, help="Path to trained model weights")
    parser.add_argument("--images",    required=True, help="Directory of test images")
    parser.add_argument("--output",    default="results", help="Output directory")
    parser.add_argument("--test_type", choices=["chain", "ablation"], default="chain")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    if args.test_type == "chain":
        run_complex_visual_chain_test(args.model, args.images, args.output)
    else:
        run_ablation_study(args.model, args.images, args.output)
