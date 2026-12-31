"""Small deterministic checks on the rules used in check_example.py."""

import unittest
from check_example import evaluate


def run_case(columns, refs):
    predictions = [{"row": 0, "col": x} for x in columns]
    marks = [
        {"detect_scene_row": 0, "detect_scene_column": x, "confidence": conf, "is_vessel": vessel}
        for x, conf, vessel in refs
    ]
    return evaluate(predictions, marks)


class ScoringTests(unittest.TestCase):
    def test_strict_gate(self):
        for dx, hits in [(19.99, 1), (20, 0)]:
            self.assertEqual(run_case([0], [(dx, "HIGH", "true")])["vessel"], hits)

    def test_one_to_one(self):
        result = run_case([0, 1], [(0, "HIGH", "true")])
        self.assertEqual((result["vessel"], result["unassigned"]), (1, 1))

    def test_cardinality_first(self):
        result = run_case([0, 15], [(1, "HIGH", "true"), (-10, "MEDIUM", "true")])
        self.assertEqual(result["vessel"], 2)

    def test_exclusions(self):
        result = run_case(
            [1, 40, 80, 120],
            [(1, "LOW", "true"), (40, "HIGH", ""), (80, "MEDIUM", "false"), (120, "HIGH", "true")],
        )
        self.assertEqual(
            (result["vessel"], result["reference_vessels"], result["scored_reports"]), (1, 1, 2)
        )

    def test_empty(self):
        self.assertEqual(run_case([], [(4, "HIGH", "true")])["reference_vessels"], 1)
        self.assertEqual(run_case([0], [])["unassigned"], 1)


if __name__ == "__main__":
    unittest.main()
