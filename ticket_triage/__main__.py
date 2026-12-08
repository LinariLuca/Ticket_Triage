"""python -m ticket_triage evaluate | classify "ticket text" """

import argparse

from . import evaluate, rules
from .generate import make_dataset
from .model import CONFIDENCE_THRESHOLD, build_model, predict_with_confidence


def main():
    parser = argparse.ArgumentParser(prog="ticket_triage")
    parser.add_argument("command", choices=["evaluate", "classify"])
    parser.add_argument("text", nargs="?", help="ticket text (classify)")
    args = parser.parse_args()
    if args.command == "evaluate":
        evaluate.print_results(evaluate.run())
        return
    if not args.text:
        parser.error("classify needs the ticket text")
    data = make_dataset(evaluate.PER_CATEGORY, list(range(8)), seed=0)  # train on every phrasing we have
    model = build_model().fit([t[0] for t in data], [t[1] for t in data])
    label, confidence = (x[0] for x in predict_with_confidence(model, [args.text]))
    print(f"model: {label} (confidence {confidence:.0%})" + ("" if confidence >= CONFIDENCE_THRESHOLD else "  -> too unsure, send to a human"))
    print(f"rules: {rules.classify(args.text)}")


if __name__ == "__main__":
    main()
