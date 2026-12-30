import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare_data import clean, question_key, split  # noqa: E402


def row(question, answer="واخا"):
    return {"messages": [{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}]}


class DataTests(unittest.TestCase):
    def test_rejects_empty_answer(self):
        self.assertIsNone(clean(row("salam", "  ")))

    def test_no_leak_between_splits(self):
        rows = [clean(row(f"question {i % 50}")) for i in range(200)]
        train, val, test = split(rows, 100, 10, 10)
        keys = [{question_key(r) for r in part} for part in (train, val, test)]
        self.assertEqual(sum(map(len, keys)), len(set().union(*keys)))
        self.assertEqual((len(train), len(val), len(test)), (30, 10, 10))


if __name__ == "__main__":
    unittest.main()
