import unittest

from analysis.recall_comparison import precision_at_shared_recall


class SharedRecallTests(unittest.TestCase):
    def test_matches_recall_without_splitting_ties_or_adding_unneeded_false_positives(self):
        labels = [1, 1, 1, 1, 1, 0, 0]
        scores = {
            "A": [0.9, 0.8, 0.7, 0.7, 0.5, 0.85, 0.6],
            "B": [0.95, 0.9, 0.85, 0.75, 0.65, 0.8, 0.7],
        }

        result = precision_at_shared_recall(labels, scores, target=0.6).set_index("model")

        self.assertEqual(result["tp"].to_dict(), {"A": 4, "B": 4})
        self.assertEqual(result["recall"].to_dict(), {"A": 0.8, "B": 0.8})
        self.assertEqual(result["cutoff"].to_dict(), {"A": 0.7, "B": 0.75})
        self.assertEqual(result["precision"].to_dict(), {"A": 0.8, "B": 0.8})
        self.assertEqual(result["fp"].to_dict(), {"A": 1, "B": 1})


if __name__ == "__main__":
    unittest.main()
