# symbolic_module/fact_converter.py
#
# Converts neural detection results into a Prolog knowledge base.
#
# Critical bugs fixed vs original:
#   1. hasattr(detections, 'key') → 'key' in detections  (was dict, not object)
#   2. in_front_of direction corrected: larger Y = lower in image = closer camera
#   3. Prolog transitivity + mutual-derivation rules removed (caused infinite
#      recursion). All pairs are already asserted as base facts.

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class KnowledgeBaseBuilder:
    def __init__(self, config):
        self.config = config
        self.spatial_threshold = 40   # pixels

    # ─────────────────────────────────────────────────────────────────────
    def convert_detections(
        self, detections, image_width, image_height, confidence_threshold=0.5
    ):
        """
        Turn a detections dict into a list of Prolog fact strings.

        detections keys expected:
            boxes   Tensor[N,4]   x1 y1 x2 y2
            scores  Tensor[N]
            colors  Tensor[N]     (optional — indices into config.COLORS)
            shapes  Tensor[N]     (optional)
            materials Tensor[N]   (optional)
            sizes   Tensor[N]     (optional)
        """
        facts = []
        boxes  = detections["boxes"].cpu().numpy()
        scores = detections["scores"].cpu().numpy()

        # Filter by confidence
        valid_indices = np.where(scores >= confidence_threshold)[0]

        object_ids      = []
        object_centers  = []
        object_sizes_px = []   # pixel areas

        for i, idx in enumerate(valid_indices):
            box    = boxes[idx]
            obj_id = f"obj{i + 1}"
            object_ids.append(obj_id)

            # ── Basic object fact ────────────────────────────────────────
            facts.append(f"object({obj_id}).")

            # ── Position ─────────────────────────────────────────────────
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            object_centers.append((cx, cy))
            facts.append(f"position({obj_id}, {cx:.1f}, {cy:.1f}).")

            # Bottom Y for depth perception (higher Y = closer to camera)
            by = float(box[3])
            facts.append(f"bottom_position({obj_id}, {cx:.1f}, {by:.1f}).")

            # ── Area / size ───────────────────────────────────────────────
            w    = box[2] - box[0]
            h    = box[3] - box[1]
            area = float(w * h)
            object_sizes_px.append(area)

            total_area = image_width * image_height
            size_label = "large" if area > total_area / 16 else "small"

            # ── Color ─────────────────────────────────────────────────────
            # FIX: was hasattr(detections, 'colors') — always False on dict
            if "colors" in detections and i < len(detections["colors"]):
                color_idx = detections["colors"][i].item()
                color = (
                    self.config.COLORS[color_idx]
                    if color_idx < len(self.config.COLORS)
                    else "gray"
                )
                facts.append(f"color({obj_id}, {color}).")
                size_label = size_label  # keep from above
            
            facts.append(f"size({obj_id}, {size_label}).")

            # ── Shape ─────────────────────────────────────────────────────
            if "shapes" in detections and i < len(detections["shapes"]):
                shape_idx = detections["shapes"][i].item()
                shape = (
                    self.config.SHAPES[shape_idx]
                    if shape_idx < len(self.config.SHAPES)
                    else "cube"
                )
                facts.append(f"shape({obj_id}, {shape}).")

            # ── Material ──────────────────────────────────────────────────
            if "materials" in detections and i < len(detections["materials"]):
                mat_idx = detections["materials"][i].item()
                material = (
                    self.config.MATERIALS[mat_idx]
                    if mat_idx < len(self.config.MATERIALS)
                    else "rubber"
                )
                facts.append(f"material({obj_id}, {material}).")

        # ── Spatial relationships (all pairs) ────────────────────────────
        thr = self.spatial_threshold
        for i, id1 in enumerate(object_ids):
            for j, id2 in enumerate(object_ids):
                if i == j:
                    continue
                x1, y1 = object_centers[i]
                x2, y2 = object_centers[j]

                # Left / right  (horizontal)
                if x1 + thr < x2:
                    facts.append(f"left_of({id1}, {id2}).")
                if x1 > x2 + thr:
                    facts.append(f"right_of({id1}, {id2}).")

                # Front / behind  (vertical — FIXED: higher Y = in front)
                # In image coordinates Y increases downward.
                # A larger Y means the object is lower in the image and
                # therefore closer to the camera (in front).
                if y1 > y2 + thr:                  # id1 is lower → in front
                    facts.append(f"in_front_of({id1}, {id2}).")
                if y1 + thr < y2:                  # id1 is higher → behind
                    facts.append(f"behind({id1}, {id2}).")

                # Distance
                dist = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
                if dist < thr * 2:
                    facts.append(f"close_to({id1}, {id2}).")
                facts.append(f"distance({id1}, {id2}, {dist:.1f}).")

        # ── Size comparisons ─────────────────────────────────────────────
        for i, id1 in enumerate(object_ids):
            for j, id2 in enumerate(object_ids):
                if i == j:
                    continue
                s1, s2 = object_sizes_px[i], object_sizes_px[j]
                if s1 > s2 * 1.2:
                    facts.append(f"larger_than({id1}, {id2}).")
                if s1 * 1.2 < s2:
                    facts.append(f"smaller_than({id1}, {id2}).")

        # ── Superlative facts ─────────────────────────────────────────────
        if object_sizes_px:
            xi = [c[0] for c in object_centers]
            yi = [c[1] for c in object_centers]

            facts.append(f"largest({object_ids[int(np.argmax(object_sizes_px))]}).")
            facts.append(f"smallest({object_ids[int(np.argmin(object_sizes_px))]}).")
            facts.append(f"leftmost({object_ids[int(np.argmin(xi))]}).")
            facts.append(f"rightmost({object_ids[int(np.argmax(xi))]}).")
            # frontmost = smallest Y (highest in image = furthest from camera)
            facts.append(f"frontmost({object_ids[int(np.argmax(yi))]}).")
            facts.append(f"backmost({object_ids[int(np.argmin(yi))]}).")

        return facts

    # ─────────────────────────────────────────────────────────────────────
    def generate_knowledge_base(
        self, detections, image_width, image_height, confidence_threshold=0.5
    ):
        """Generate a complete Prolog program string from detections."""
        facts = self.convert_detections(
            detections, image_width, image_height, confidence_threshold
        )

        # ── Group facts by predicate for tidiness ─────────────────────────
        predicate_groups: dict = {}
        for fact in facts:
            pred = fact.split("(")[0]
            predicate_groups.setdefault(pred, []).append(fact)

        # ── Discontiguous declarations ────────────────────────────────────
        discontiguous_preds = [
            "object/1", "position/3", "bottom_position/3", "distance/3",
            "size/2", "color/2", "shape/2", "material/2",
            "left_of/2", "right_of/2", "in_front_of/2", "behind/2",
            "close_to/2", "larger_than/2", "smaller_than/2",
            "largest/1", "smallest/1",
            "leftmost/1", "rightmost/1", "frontmost/1", "backmost/1",
        ]
        lines = [f":- discontiguous {p}." for p in discontiguous_preds]

        # ── Base facts ────────────────────────────────────────────────────
        for pred in sorted(predicate_groups.keys()):
            lines.extend(predicate_groups[pred])

        # ── Derived rules (no transitivity — all pairs already asserted) ──
        # Removed transitivity rules (left_of(X,Z):-left_of(X,Y),left_of(Y,Z))
        # and mutual-derivation rules (right_of:-left_of and vice-versa)
        # because: (a) all pairs are asserted as base facts already, and
        # (b) combined with tabling they cause infinite loops in SWI-Prolog.
        rules = [
            # Between: Y is between X and Z
            "between(Y, X, Z) :- left_of(X, Y),  right_of(Z, Y).",
            "between(Y, X, Z) :- right_of(X, Y), left_of(Z,  Y).",
            "between(Y, X, Z) :- in_front_of(X, Y), behind(Z, Y).",
            "between(Y, X, Z) :- behind(X, Y), in_front_of(Z, Y).",

            # Grouping
            "same(X, X).",
            "same_color(X, Y)    :- color(X, C),    color(Y, C),    \\+ same(X, Y).",
            "same_shape(X, Y)    :- shape(X, S),    shape(Y, S),    \\+ same(X, Y).",
            "same_material(X, Y) :- material(X, M), material(Y, M), \\+ same(X, Y).",
            "same_size(X, Y)     :- size(X, S),     size(Y, S),     \\+ same(X, Y).",

            # Proximity / occlusion
            ":- use_module(library(aggregate)).",
            "count_close_objects(Y, C) :- aggregate_all(count, close_to(_, Y), C).",
            "surrounding(X, Y) :- object(X), object(Y), \\+ same(X, Y), "
                "close_to(X, Y), count_close_objects(Y, C), C >= 3.",
            "occludes(X, Y)        :- in_front_of(X, Y), close_to(X, Y).",
            "visible_without(X, Y) :- object(X), object(Y), \\+ occludes(Y, X).",
        ]
        lines.extend(rules)

        return "\n".join(lines)
