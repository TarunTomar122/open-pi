# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.14.1", "numpy==2.5.5", "pyarrow==26.0.1", "pillow==13.0.0"]
# ///
"""Run with uv run stages/02-base-vla/test_gate.py. No checkpoint or dataset needed."""
import sys
import unittest
from importlib.util import find_spec
from types import ModuleType
from unittest.mock import patch

# The stage-1 policy imports torchvision for ResNet, which these scoring tests never build.
if __name__ == "__main__" and find_spec("torchvision") is None:
    sys.modules["torchvision"] = ModuleType("torchvision")
import gate


class TestGate(unittest.TestCase):
    def test_single_record(self):
        for rows in ([0], [2, 2, 2], [4]):
            swapped = gate.shuffled_rows(rows, seed=7, n_records=5)
            self.assertEqual(swapped, gate.shuffled_rows(rows, seed=7, n_records=5))
            self.assertEqual(swapped, [swapped[0]] * len(rows))
            self.assertIn(swapped[0], range(5))
            self.assertNotEqual(swapped[0], rows[0])

    def test_no_alternative(self):
        self.assertEqual(gate.shuffled_rows([0, 0], 7), [0, 0])
        for rows, size in (([], 2), ([0], 1), ([0], 0), ([-1], 2), ([2], 2)):
            self.assertEqual(gate.shuffled_rows(rows, n_records=size), rows)

    def test_shuffled_cycle(self):
        rows = [5, 1, 3, 5, 7]
        self.assertEqual(gate.shuffled_rows(rows, 7), [1, 3, 7, 1, 5])
        self.assertEqual(gate.shuffled_rows(rows, 7, n_records=20), gate.shuffled_rows(rows, 7))

    def test_wrong_picture_gate(self):
        class Records(list):
            image = list.__getitem__

        def questions(root, sources, **kwargs):
            answers = Records(["red", "blue"] if sources == ["vqav2"] else ["[0,0,1,1]", "[2,2,3,3]"])
            return answers, [(0, "Which?", answers[0])]

        # Each synthetic image supplies its own answer, so only the correct picture can score.
        with patch.object(gate, "heldout_questions", questions), \
             patch.object(gate, "generate", lambda v, p, images, *args, **kwargs: images):
            scores = gate.run_gate(None, None, None, "cpu", None, max_vqa=1, max_box=1)
        self.assertEqual(gate.se_diff(1, 1, 0, 1), 0)
        self.assertEqual(gate.se_diff(0.5, 2, 0.5, 2), 0.5)
        result = gate.verdict(scores, absolute=True)
        self.assertTrue(result["pass"], result["why"])
        self.assertEqual(result["shuffle_drop_vqa"], 1)
        self.assertEqual(result["shuffle_drop_box_iou50"], 1)


if __name__ == "__main__":
    unittest.main()
