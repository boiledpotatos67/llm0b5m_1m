import argparse
import os

from .run_config import load_yaml, parse_value, set_path, split_overrides, truthy_words


def enabled(kind, cfg, overrides=()):
    # doc 7.3 precedence: environment variable > command-line override > config file
    var = f"LLM4B_DISABLE_{kind.upper()}"
    if os.environ.get(var, "").strip().lower() in truthy_words:
        return False, f"env {var}"
    section = ((cfg or {}).get("post_training") or {}).get(kind) or {}
    value = section.get("enabled", kind == "rl")
    if isinstance(value, str):
        value = value.strip().lower() in truthy_words
    return bool(value), "flag" if f"post_training.{kind}.enabled" in set(overrides) else "config"


def stop_requested(out_dir, kind):
    return any(os.path.exists(os.path.join(out_dir, name)) for name in (f"STOP_{kind.upper()}", "STOP"))


class Switches:
    # post-training loops call state() every step; off means: finish the step, save, revert to best, log why
    def __init__(self, cfg, out_dir, overrides=()):
        self.cfg, self.out_dir, self.overrides = cfg, out_dir, list(overrides)

    def state(self, kind):
        on, why = enabled(kind, self.cfg, self.overrides)
        if on and stop_requested(self.out_dir, kind):
            return False, f"STOP_{kind.upper()} file"
        return on, why


def main():
    ap = argparse.ArgumentParser(description="show whether forced rl and self-rl are on, and why")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out_dir", default=None)
    a, extra = ap.parse_known_args()
    sets, _ = split_overrides(extra)
    cfg = load_yaml(a.config)
    for k, v in sets:
        set_path(cfg, k, parse_value(v))
    out_dir = a.out_dir or (cfg.get("run") or {}).get("output_dir", ".")
    sw = Switches(cfg, out_dir, [k for k, _ in sets])
    for kind in ("rl", "self_rl"):
        on, why = sw.state(kind)
        print(f"{kind}: {'on' if on else 'off'} ({why})")


if __name__ == "__main__":
    main()
