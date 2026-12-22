"""Tests of prepare.py, with made-up questions:  python tools/data/test_prepare.py"""

import unittest

from prepare import boxed, final_number, near_copies, split

TEST = {"t1": "A farmer has 12 red hens and 7 brown hens, and he sells 5 of them at the market on Monday."}


class Prepare(unittest.TestCase):
    def removed(self, text):
        return near_copies({"p": text}, TEST) == {"p"}

    def test_near_copies_are_removed(self):
        # The same words with other punctuation, spacing and capitals.
        self.assertTrue(self.removed("a farmer has 12 RED hens, and 7 brown hens and he sells 5 of them at the market on monday"))
        # The first half is the same.
        self.assertTrue(self.removed("A farmer has 12 red hens and 7 brown hens, and he sells 5 to his only neighbour."))
        # The whole test question, with much more around it.
        self.assertTrue(self.removed("Once upon a time in a very small village far away from here, " * 3 + TEST["t1"]))
        # Only the topic is shared.
        self.assertFalse(self.removed("A farmer has 30 hens. He buys 5 more at the market. How many hens does he have now?"))
        self.assertFalse(self.removed("How many hens?"))

    def test_short_questions_must_be_equal(self):
        self.assertEqual(near_copies({"a": "Compute 1 + 2.", "b": "Compute 1 + 3."}, {"t": "compute $1+2$"}), {"a"})

    def test_answers_are_extracted(self):
        self.assertEqual(boxed(r"So \boxed{3} is wrong, and it is $\boxed{\frac{1}{2}}$."), r"\frac{1}{2}")
        self.assertEqual(boxed(r"We get \boxed 7."), "7")
        self.assertEqual(boxed(r"It is \fbox{x^{2}}"), "x^{2}")
        self.assertEqual(boxed(r"\boxed{\text{a \} b}}"), r"\text{a \} b}")
        self.assertRaises(ValueError, boxed, "no answer here")
        self.assertRaises(ValueError, boxed, r"\boxed{open")
        self.assertEqual(final_number("6 * 2 = 12 #1\n#### 1,234"), "1234")
        self.assertEqual(final_number("so\n#### -5 "), "-5")
        self.assertRaises(ValueError, final_number, "12")

    def test_the_split_is_repeatable(self):
        ids = [f"q{i}" for i in range(100)]
        check, pool = split(ids, 10)
        self.assertEqual((check, pool), split(list(reversed(ids)), 10))
        self.assertEqual((len(check), len(pool)), (10, 90))
        self.assertFalse(set(check) & set(pool))


if __name__ == "__main__":
    unittest.main()
