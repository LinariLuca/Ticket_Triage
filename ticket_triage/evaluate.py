"""Compare rules and model on two tests: phrasings seen in training, and phrasings never seen."""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

from . import rules
from .generate import CATEGORIES, make_dataset
from .model import CONFIDENCE_THRESHOLD, build_model, predict_with_confidence

ROOT = Path(__file__).resolve().parent.parent
SEEN, UNSEEN = list(range(6)), [6, 7]  # phrasing indices used for training / only for the hard test
PER_CATEGORY = 400


def scores(truth: List[str], predicted) -> Dict[str, float]:
    return {"accuracy": accuracy_score(truth, predicted), "macro_f1": f1_score(truth, predicted, average="macro")}


def run(out_dir=None, seed: int = 0) -> dict:
    out = Path(out_dir or ROOT / "docs")
    out.mkdir(exist_ok=True)
    train = make_dataset(PER_CATEGORY, SEEN, seed)
    tests = {"seen phrasings": make_dataset(PER_CATEGORY // 4, SEEN, seed + 1),      # new tickets, same phrasings as training
             "unseen phrasings": make_dataset(PER_CATEGORY // 4, UNSEEN, seed + 2)}  # phrasings the model never saw
    model = build_model().fit([t[0] for t in train], [t[1] for t in train])
    results: dict = {"train_tickets": len(train), "tests": {}}
    for name, data in tests.items():
        texts, truth = [t[0] for t in data], [t[1] for t in data]
        labels, confidence = predict_with_confidence(model, texts)
        sure = confidence >= CONFIDENCE_THRESHOLD
        results["tests"][name] = {
            "tickets": len(data),
            "rules": scores(truth, [rules.classify(t) for t in texts]),
            "model": scores(truth, labels),
            # Automatic routing only when the model is confident; the rest goes to a human.
            "model_when_confident": {"share_routed_automatically": float(sure.mean()),
                                     "accuracy_of_those": accuracy_score(np.array(truth)[sure], labels[sure]) if sure.any() else None}}
        if name == "unseen phrasings":
            display = ConfusionMatrixDisplay.from_predictions(truth, labels, labels=CATEGORIES, xticks_rotation=30, colorbar=False)
            display.ax_.set_title("Model on unseen phrasings")
            display.figure_.tight_layout()
            display.figure_.savefig(out / "confusion_unseen.png", dpi=130)
    # Does the model get better when the training tickets are written in more different ways? (same hard test every time)
    hard_texts, hard_truth = [t[0] for t in tests["unseen phrasings"]], [t[1] for t in tests["unseen phrasings"]]
    results["accuracy_by_training_phrasings"] = {}
    for k in (1, 2, 4, 6):
        data = make_dataset(PER_CATEGORY, list(range(k)), seed)
        small = build_model().fit([t[0] for t in data], [t[1] for t in data])
        results["accuracy_by_training_phrasings"][k] = accuracy_score(hard_truth, small.predict(hard_texts))
    (out / "results.json").write_text(json.dumps(results, indent=2))
    return results


def print_results(results: dict) -> None:
    print("ML accuracy on unseen phrasings, by number of different phrasings per category in training:",
          {k: f"{v:.0%}" for k, v in results["accuracy_by_training_phrasings"].items()})
    for name, r in results["tests"].items():
        print(f"\n{name} ({r['tickets']} tickets)")
        print(f"  keyword rules : accuracy {r['rules']['accuracy']:.1%}   macro-F1 {r['rules']['macro_f1']:.3f}")
        print(f"  ML model      : accuracy {r['model']['accuracy']:.1%}   macro-F1 {r['model']['macro_f1']:.3f}")
        c = r["model_when_confident"]
        print(f"  ML, routing only if confident >= {CONFIDENCE_THRESHOLD}: {c['share_routed_automatically']:.0%} routed, accuracy of those {c['accuracy_of_those']:.1%}")
