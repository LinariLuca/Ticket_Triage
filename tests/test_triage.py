import random
import tempfile
import unittest
from pathlib import Path

from ticket_triage import rules
from ticket_triage.evaluate import SEEN, UNSEEN, run
from ticket_triage.generate import CATEGORIES, TEMPLATES, make_dataset
from ticket_triage.model import build_model, predict_with_confidence


class GeneratorTest(unittest.TestCase):
    def test_same_seed_same_tickets_and_balanced_labels(self):
        a, b = make_dataset(20, SEEN, 1), make_dataset(20, SEEN, 1)
        self.assertEqual(a, b)
        self.assertEqual({c: sum(t[1] == c for t in a) for c in CATEGORIES}, {c: 20 for c in CATEGORIES})

    def test_train_and_hard_test_use_different_phrasings(self):
        self.assertFalse(set(SEEN) & set(UNSEEN))
        self.assertTrue({t[2] for t in make_dataset(50, UNSEEN, 2)} <= set(UNSEEN))
        self.assertTrue(all(len(v) == 8 for v in TEMPLATES.values()))

    def test_distractor_sentences_also_respect_the_phrasing_groups(self):
        # No ticket built from the training phrasings may contain a held-out phrasing, not even as a second problem.
        held_out = {TEMPLATES[c][i].split("{")[0] for c in CATEGORIES for i in UNSEEN}
        for text, _, _ in make_dataset(300, SEEN, 4):
            self.assertFalse(any(h.lower() in text.lower() for h in held_out if len(h) > 15), text)

    def test_no_unfilled_placeholders(self):
        self.assertFalse(any("{" in t[0] for t in make_dataset(100, list(range(8)), 3)))


class RulesTest(unittest.TestCase):
    def test_obvious_cases_and_unknown(self):
        self.assertEqual(rules.classify("La fattura è sbagliata"), "billing")
        self.assertEqual(rules.classify("Non ricordo la password"), "account")
        self.assertEqual(rules.classify("Buongiorno, volevo salutarvi"), rules.UNKNOWN)

    def test_a_tie_goes_to_a_human(self):
        self.assertEqual(rules.classify("fattura password"), rules.UNKNOWN)


class ModelTest(unittest.TestCase):
    def test_learns_and_gives_a_confidence(self):
        train = make_dataset(100, SEEN, 0)
        model = build_model().fit([t[0] for t in train], [t[1] for t in train])
        labels, confidence = predict_with_confidence(model, ["Non riesco a scaricare la fattura di marzo", "Ho dimenticato la password"])
        self.assertEqual(list(labels), ["billing", "account"])
        self.assertTrue(all(0 < c <= 1 for c in confidence))

    def test_full_evaluation_hard_test_is_harder_and_variety_helps(self):
        with tempfile.TemporaryDirectory() as folder:
            results = run(Path(folder), seed=0)
            self.assertTrue((Path(folder) / "confusion_unseen.png").exists())
        hard, easy = results["tests"]["unseen phrasings"], results["tests"]["seen phrasings"]
        self.assertGreater(hard["model"]["accuracy"], 0.25)                      # above the 20% of guessing
        self.assertGreater(easy["model"]["accuracy"], hard["model"]["accuracy"] + 0.3)  # unseen phrasings are much harder
        self.assertGreater(easy["model"]["accuracy"], easy["rules"]["accuracy"])
        by_variety = results["accuracy_by_training_phrasings"]
        self.assertGreater(by_variety[6], by_variety[1])                          # more variety in training, better on new text


if __name__ == "__main__":
    unittest.main()
