import copy

reward_version = "v2"
defaults = {"correct": 1.0, "wrong": 0.0, "truncated_no_loop": "mask", "loop_penalty": -0.5,
            "efficiency_bonus": {"enabled": False, "max": 0.1, "among_correct_only": True}}


def merged(cfg):
    c = copy.deepcopy(defaults)
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
        else:
            c[k] = v
    return c


def shape_rewards(results, cfg=None, penalize_loops=True):
    # results: dicts with correct, loop, truncated, length -> (rewards, loss mask)
    c = merged(cfg)
    rewards, mask = [], []
    for r in results:
        if r.get("loop") and penalize_loops:
            rewards.append(float(c["loop_penalty"]))
            mask.append(1.0)
        elif r.get("truncated") and not r.get("correct") and c["truncated_no_loop"] == "mask":
            rewards.append(0.0)
            mask.append(0.0)
        else:
            rewards.append(float(c["correct"] if r.get("correct") else c["wrong"]))
            mask.append(1.0)
    eb = c["efficiency_bonus"]
    if eb.get("enabled"):
        idx = [i for i, r in enumerate(results) if r.get("correct") and mask[i] and not r.get("loop")]
        lens = [results[i]["length"] for i in idx]
        if len(idx) > 1 and max(lens) > min(lens):
            lo, hi = min(lens), max(lens)
            for i in idx:
                rewards[i] += eb["max"] * (hi - results[i]["length"]) / (hi - lo)
    return rewards, mask
