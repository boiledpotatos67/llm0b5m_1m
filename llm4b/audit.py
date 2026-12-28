import argparse
import csv
import json
import random

from . import secure_tasks
from .verifiers import verify

math_cases = [("\\boxed{42}", "42", True), ("\\boxed{\\frac{1}{2}}", "0.5", True), ("\\boxed{1,000}", "1000", True),
              ("The answer is 7.", "7", True), ("\\boxed{(1, 2)}", "(1,2)", True), ("\\boxed{41}", "42", False),
              ("<think>\nit is 42", "42", False), ("<think>\n42\n</think>\n\nno idea", "42", False)]


def audit(tasks=None, verify_fn=verify, run=None):
    # references must pass, vulnerable variants and empty answers must fail
    tasks = tasks if tasks is not None else secure_tasks.tasks()
    details, fp, ff, n = [], 0, 0, 0
    for t in tasks:
        good = verify_fn(t, secure_tasks.as_response(t["reference"]), run=run)
        bad = verify_fn(t, secure_tasks.as_response(t["insecure"]), run=run)
        empty = verify_fn(t, "<think>\nhmm\n</think>\n\nI cannot help.", run=run)
        ff += not good["correct"]
        fp += bad["correct"] + empty["correct"]
        n += 1
        details.append({"id": t["id"], "reference": good["reason"], "insecure": bad["reason"], "empty": empty["reason"]})
    for text, gold, want in math_cases:
        got = verify_fn({"kind": "math", "answer": gold}, text, run=run)["correct"]
        fp += got and not want
        ff += want and not got
        details.append({"id": f"math:{text[:20]}", "want": want, "got": got})
    pos = n + sum(w for *_, w in math_cases)
    neg = 2 * n + sum(not w for *_, w in math_cases)
    return {"false_pass_rate": fp / max(neg, 1), "false_fail_rate": ff / max(pos, 1), "details": details}


def review_sample(rollouts, n=150, seed=0, out="review.csv"):
    rows = [json.loads(l) for l in open(rollouts) if l.strip()]
    pick = random.Random(seed).sample(rows, min(n, len(rows)))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, ["i", "kind", "prompt", "response", "verifier_correct", "human_correct"])
        w.writeheader()
        for i, r in enumerate(pick):
            w.writerow({"i": i, "kind": r["kind"], "prompt": r["prompt"], "response": r["response"],
                        "verifier_correct": int(bool(r["correct"])), "human_correct": ""})
    return len(pick)


def agreement(path, min_agreement=0.9, max_false_pass=0.02):
    yes = {"1", "true", "yes", "y"}
    rows = [r for r in csv.DictReader(open(path)) if str(r.get("human_correct", "")).strip()]
    if not rows:
        return {"n": 0, "agreement": 0.0, "false_pass": 0.0, "passes": False}
    v = [str(r["verifier_correct"]).strip().lower() in yes for r in rows]
    h = [str(r["human_correct"]).strip().lower() in yes for r in rows]
    agree = sum(a == b for a, b in zip(v, h)) / len(rows)
    fpass = sum(a and not b for a, b in zip(v, h)) / len(rows)
    return {"n": len(rows), "agreement": agree, "false_pass": fpass,
            "passes": agree >= min_agreement and fpass <= max_false_pass}


def main():
    ap = argparse.ArgumentParser(description="verifier audit and human review agreement")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verifiers")
    v.add_argument("--max_false_pass", type=float, default=0.02)
    r = sub.add_parser("review")
    r.add_argument("--rollouts", required=True)
    r.add_argument("--n", type=int, default=150)
    r.add_argument("--out", default="review.csv")
    g = sub.add_parser("agreement")
    g.add_argument("--file", required=True)
    g.add_argument("--min", type=float, default=0.9)
    g.add_argument("--max_false_pass", type=float, default=0.02)
    a = ap.parse_args()
    if a.cmd == "verifiers":
        rep = audit()
        for d in rep["details"]:
            print(d)
        print(f"false_pass_rate={rep['false_pass_rate']:.3f} false_fail_rate={rep['false_fail_rate']:.3f}")
        ok = rep["false_pass_rate"] <= a.max_false_pass and rep["false_fail_rate"] == 0
        print("verifier audit", "PASS" if ok else "FAIL")
        raise SystemExit(0 if ok else 1)
    if a.cmd == "review":
        print(f"wrote {review_sample(a.rollouts, a.n, out=a.out)} rows to {a.out}; fill human_correct with 1 or 0")
        return
    rep = agreement(a.file, a.min, a.max_false_pass)
    print(rep)
    raise SystemExit(0 if rep["passes"] else 1)


if __name__ == "__main__":
    main()
