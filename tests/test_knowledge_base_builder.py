"""
tests/test_fact_converter.py

Verifies the two critical bugs fixed in symbolic_module/fact_converter.py:
  1. color/shape/material facts ARE written (dict key access, not hasattr)
  2. in_front_of spatial direction is correct (high Y = in front)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest
from symbolic.knowledge_base_builder import KnowledgeBaseBuilder
from neural.config import Config


@pytest.fixture
def fc():
    return KnowledgeBaseBuilder(Config())


def make_detections(boxes, scores, colors=None, shapes=None, materials=None, sizes=None):
    """Helper to build a minimal detections dict."""
    d = {
        'boxes':  torch.tensor(boxes,  dtype=torch.float32),
        'scores': torch.tensor(scores, dtype=torch.float32),
    }
    if colors    is not None: d['colors']    = torch.tensor(colors)
    if shapes    is not None: d['shapes']    = torch.tensor(shapes)
    if materials is not None: d['materials'] = torch.tensor(materials)
    if sizes     is not None: d['sizes']     = torch.tensor(sizes)
    return d


class TestAttributeFacts:
    """BUG-FIX #1: attributes must appear in knowledge base."""

    def test_color_fact_written(self, fc):
        det = make_detections(
            boxes=[[10, 10, 100, 100]],
            scores=[0.9],
            colors=[1],    # index 1 = 'red'
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'color(obj1, red).' in kb, \
            "color fact must be written — hasattr dict bug still present"

    def test_shape_fact_written(self, fc):
        det = make_detections(
            boxes=[[10, 10, 100, 100]],
            scores=[0.9],
            shapes=[1],    # index 1 = 'sphere'
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'shape(obj1, sphere).' in kb, \
            "shape fact must be written"

    def test_material_fact_written(self, fc):
        det = make_detections(
            boxes=[[10, 10, 100, 100]],
            scores=[0.9],
            materials=[1],  # index 1 = 'metal'
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'material(obj1, metal).' in kb, \
            "material fact must be written"

    def test_all_attributes_written(self, fc):
        det = make_detections(
            boxes=[[10, 10, 100, 100]],
            scores=[0.9],
            colors=[2],     # 'blue'
            shapes=[0],     # 'cube'
            materials=[0],  # 'rubber'
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'color(obj1, blue).'   in kb
        assert 'shape(obj1, cube).'   in kb
        assert 'material(obj1, rubber).' in kb

    def test_no_attributes_still_has_object_fact(self, fc):
        """Even without attribute tensors, object() fact must exist."""
        det = make_detections(
            boxes=[[10, 10, 100, 100]],
            scores=[0.9],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'object(obj1).' in kb

    def test_low_confidence_filtered(self, fc):
        """Objects below threshold must not appear."""
        det = make_detections(
            boxes=[[10, 10, 100, 100]],
            scores=[0.1],
            colors=[0],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'object(obj1).' not in kb


class TestSpatialDirection:
    """BUG-FIX #2: in_front_of must mean higher Y (lower in image = closer camera)."""

    def test_in_front_of_direction(self, fc):
        # obj1 at y_center=200 (lower in image = in front)
        # obj2 at y_center=50  (higher in image = behind)
        det = make_detections(
            boxes=[
                [50,  170, 150, 230],   # obj1: cy≈200  (in front)
                [250,  20, 350,  80],   # obj2: cy≈50   (behind)
            ],
            scores=[0.9, 0.9],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'in_front_of(obj1, obj2).' in kb, \
            "obj1 (lower in image) should be in_front_of obj2"
        assert 'behind(obj2, obj1).' in kb, \
            "obj2 (higher in image) should be behind obj1"

    def test_behind_direction(self, fc):
        # obj1 at y=50 (higher = farther from camera = behind)
        # obj2 at y=200 (lower = closer to camera = in front)
        det = make_detections(
            boxes=[
                [50,  20, 150,  80],   # obj1: cy≈50  (behind)
                [250, 170, 350, 230],  # obj2: cy≈200 (in front)
            ],
            scores=[0.9, 0.9],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'behind(obj1, obj2).' in kb, \
            "obj1 (higher in image) should be behind obj2"
        assert 'in_front_of(obj2, obj1).' in kb

    def test_left_right_direction(self, fc):
        det = make_detections(
            boxes=[
                [10,  50, 110, 150],   # obj1: cx≈60   (left)
                [300, 50, 400, 150],   # obj2: cx≈350  (right)
            ],
            scores=[0.9, 0.9],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'left_of(obj1, obj2).'  in kb
        assert 'right_of(obj2, obj1).' in kb


class TestMultipleObjects:
    def test_multiple_objects_all_indexed(self, fc):
        det = make_detections(
            boxes=[
                [10, 10, 80,  80],
                [200, 10, 280, 80],
                [10, 200, 80, 280],
            ],
            scores=[0.9, 0.85, 0.8],
            colors=[0, 1, 2],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'object(obj1).' in kb
        assert 'object(obj2).' in kb
        assert 'object(obj3).' in kb
        assert 'color(obj1, gray).' in kb
        assert 'color(obj2, red).'  in kb
        assert 'color(obj3, blue).' in kb

    def test_superlative_facts_generated(self, fc):
        det = make_detections(
            boxes=[
                [10, 10, 60,  60],    # small area
                [200, 10, 380, 300],  # large area
            ],
            scores=[0.9, 0.9],
        )
        kb = fc.generate_knowledge_base(det, 480, 320, confidence_threshold=0.5)
        assert 'largest(obj2).'  in kb
        assert 'smallest(obj1).' in kb
