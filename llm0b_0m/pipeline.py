import argparse
import json
import os

gates = {"loop": 0.03, "boxed_in_chat": 0.03, "think_leak": 0.03, "stopped": 0.9}


def sec_per_step(log_path):
    # training speed from an sft_log.jsonl, ignoring the slower first steps
    rows = [json.loads(l) for l in open(log_path) if l.strip()]
    rows = [r for r in rows if r["step"] >= 10] or rows
    a, b = rows[0], rows[-1]
    return (b["sec"] - a["sec"]) / max(1, b["step"] - a["step"])


def plan_steps(logs, hours):
    # steps that fit the time budget at the slowest measured speed
    sec = max(sec_per_step(p) for p in logs)
    return {"sec_per_step": round(sec, 4), "steps": int(hours * 3600 / sec)}


def check_gates(chat):
    # nothink chat summary -> names of failed gates
    fails = [k for k in ("loop", "boxed_in_chat", "think_leak") if chat[k] > gates[k]]
    if chat["stopped"] < gates["stopped"]:
        fails.append("stopped")
    return fails


def pick(runs):
    # best run among those passing the chat gates, by gsm8k accuracy with thinking
    table = []
    for r in runs:
        g = json.load(open(os.path.join(r, "gsm8k.json")))
        c = json.load(open(os.path.join(r, "chat_summary.json")))
        table.append({"run": r, "gsm8k_think": g["think"]["acc"], "gsm8k_nothink": g["nothink"]["acc"],
                      "loop_think": g["think"]["loop_rate"], "chat": c["nothink"], "fails": check_gates(c["nothink"])})
    ok = [t for t in table if not t["fails"]]
    best = max(ok, key=lambda t: t["gsm8k_think"])["run"] if ok else None
    return best, table


def main():
    ap = argparse.ArgumentParser(description="stage helpers: plan sft steps from measured speed, pick the best run")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("speed")
    s.add_argument("--logs", nargs="+", required=True)
    s.add_argument("--hours", type=float, required=True)
    s.add_argument("--out", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "speed":
        res = plan_steps(a.logs, a.hours)
    else:
        best, table = pick(a.runs)
        res = {"best": best, "runs": table}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
