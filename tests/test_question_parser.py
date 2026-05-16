"""
tests/test_query_parser.py

Verifies the QuestionParser correctly identifies question types
and extracts parameters from natural language queries.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from symbolic.question_parser import QuestionParser
from neural.config import Config


@pytest.fixture
def parser():
    return QuestionParser(Config())


class TestQuestionTypeDetection:
    def test_count_question(self, parser):
        r = parser.parse_question("How many red cubes are there?")
        assert r['type'] == 'count'

    def test_exist_question(self, parser):
        r = parser.parse_question("Is there a blue sphere?")
        assert r['type'] == 'exist'

    def test_attribute_question_color(self, parser):
        r = parser.parse_question("What color is the small cube?")
        assert r['type'] == 'query_attribute'
        assert r['params']['attribute'] == 'color'

    def test_attribute_question_shape(self, parser):
        r = parser.parse_question("What shape is the metal object?")
        assert r['type'] == 'query_attribute'
        assert r['params']['attribute'] == 'shape'

    def test_between_question(self, parser):
        r = parser.parse_question("How many objects are between the red cube and the blue sphere?")
        assert r['type'] == 'between'

    def test_chain_reasoning_question(self, parser):
        r = parser.parse_question(
            "What is the color of the object that is to the right of the small cube?"
        )
        assert r['type'] == 'chain_reasoning'


class TestParameterExtraction:
    def test_color_extracted(self, parser):
        r = parser.parse_question("How many red objects are there?")
        assert r['params'].get('color') == 'red'

    def test_shape_extracted(self, parser):
        # QuestionParser matches singular shape names (regex: \bcube\b etc.)
        r = parser.parse_question("How many cube objects are there?")
        assert r['params'].get('shape') == 'cube'

    def test_material_extracted(self, parser):
        r = parser.parse_question("Is there a metal object?")
        assert r['params'].get('material') == 'metal'

    def test_size_extracted(self, parser):
        r = parser.parse_question("How many small objects are there?")
        assert r['params'].get('size') == 'small'

    def test_spatial_relation_extracted(self, parser):
        r = parser.parse_question("How many objects are to the left of the red sphere?")
        assert r['params'].get('relation') == 'left_of'

    def test_between_refs_extracted(self, parser):
        r = parser.parse_question(
            "How many objects are between the red cube and the blue sphere?"
        )
        p = r['params']
        assert p.get('ref1_color') == 'red'
        assert p.get('ref1_shape') == 'cube'
        assert p.get('ref2_color') == 'blue'
        assert p.get('ref2_shape') == 'sphere'

    def test_chain_target_attribute(self, parser):
        r = parser.parse_question(
            "What is the color of the object that is to the right of the small cube?"
        )
        assert r['params'].get('target_attribute') == 'color'

    def test_original_question_preserved(self, parser):
        q = "How many red cubes are there?"
        r = parser.parse_question(q)
        assert q.lower() in r['original_question']
