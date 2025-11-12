import os, pickle, json, argparse
from pathlib import Path
from collections import defaultdict

def find_project_root() -> Path:
    # Prefer DOORWAY_ROOT, else walk up until we see expected folders
    env = os.environ.get("DOORWAY_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    # fallbacks: current dir or parents that look like the project
    here = Path.cwd()
    for p in [here, *here.parents]:
        if (p / "model").exists() and (p / "src").exists():
            return p.resolve()
    # last resort: user default path (adjust if needed)
    return Path(r"C:\Users\pyppr\projects\Door_detection_terminators").resolve()

def load_model(project_root: Path):
    model_path = project_root / "model" / "sensor_fusion_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    if not isinstance(model, dict):
        raise TypeError("Pickle did not load a dict. Expected keys: 'prior', 'cpts'.")
    if "prior" not in model or "cpts" not in model:
        raise KeyError("Model missing required keys 'prior' and/or 'cpts'.")
    return model, model_path

def summarize_prior(prior: dict, top: int = 10):
    items = sorted(prior.items(), key=lambda kv: kv[1], reverse=True)
    print("\n[PRIOR] (top states)")
    for k, v in items[:top]:
        print(f"  {k:<16} {v:.4f}")
    s = sum(prior.values())
    print(f"  sum = {s:.6f}  (should be ~1.0)\n")

def list_features(cpts: dict):
    print("[CPTS] Features available:")
    for feat in sorted(cpts.keys()):
        locs, vals, table = cpts[feat] if isinstance(cpts[feat], (tuple, list)) and len(cpts[feat])==3 else ([],[],{})
        # try to infer counts
        try:
            num_locs = len(locs) if isinstance(locs, (list, tuple)) else len({k for k in table.keys()})
        except Exception:
            num_locs = len(table)
        try:
            # union of all observed bins across states
            vset = set()
            for st in table:
                vset.update(table[st].keys())
            num_vals = len(vset)
        except Exception:
            num_vals = 0
        print(f"  {feat:<8} states≈{num_locs:<4} value_bins≈{num_vals}")

def show_feature(cpts: dict, feat: str, top_states: int = 8, top_bins: int = 8):
    if feat not in cpts:
        # allow case-insensitive match
        keys_lower = {k.lower(): k for k in cpts.keys()}
        if feat.lower() in keys_lower:
            feat = keys_lower[feat.lower()]
        else:
            raise KeyError(f"Feature '{feat}' not found. Available: {', '.join(sorted(cpts.keys()))}")

    locs, vals, table = cpts[feat] if isinstance(cpts[feat], (tuple, list)) and len(cpts[feat])==3 else ([],[],cpts[feat])

    # If locs/vals are empty, try to infer from table
    if not locs:
        locs = list(sorted(table.keys()))
    if not vals:
        bins = set()
        for st in table:
            bins.update(table[st].keys())
        vals = list(sorted(bins))

    print(f"\n[FEATURE] {feat}")
    print(f"  states: {len(locs)}   bins: {len(vals)} (showing top probs)")
    # For each state, show the top 'top_bins' bins by likelihood
    for st in locs[:]:
        row = table.get(st, {})
        if not row:
            continue
        top_items = sorted(row.items(), key=lambda kv: kv[1], reverse=True)[:top_bins]
        s = sum(row.values()) or 0.0
        print(f"  - {st}: (sum={s:.3f})  top bins: " + ", ".join(f"{b}:{p:.3f}" for b,p in top_items))

def export_csv(cpts: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv
    for feat, packed in cpts.items():
        locs, vals, table = packed if isinstance(packed, (tuple, list)) and len(packed)==3 else ([],[],packed)
        if not locs:
            locs = list(sorted(table.keys()))
        if not vals:
            bins = set()
            for st in table:
                bins.update(table[st].keys())
            vals = list(sorted(bins))

        csv_path = out_dir / f"CPT_{feat}.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["state", "bin", "prob"])
            for st in locs:
                row = table.get(st, {})
                for b in vals:
                    p = row.get(b, 0.0)
                    w.writerow([st, b, p])
        print(f"[write] {csv_path}")

def demo_single_update(model: dict, readings_example: dict, pid_obs=(0,0,0), door_states=("Door_Start","Door","Door_Passed")):
    prior = model["prior"]; cpts = model["cpts"]

    # multiply prior by each likelihood
    post = dict(prior)
    def mul_like(feat, val):
        locs, vals, table = cpts.get(feat, ([], [], {}))
        for loc in list(post.keys()):
            post[loc] = post[loc] * table.get(loc, {}).get(val, 1e-9)

    for feat, val in readings_example.items():
        mul_like(feat, val)

    for feat, val in zip(["P","I","D"], pid_obs):
        mul_like(feat, val)

    s = sum(post.values()) or 1.0
    for k in post:
        post[k] /= s

    pdoor = sum(post.get(s, 0.0) for s in door_states)
    pred = max(post, key=post.get)
    return post, pdoor, pred

def main():
    ap = argparse.ArgumentParser(description="Inspect sensor_fusion_model.pkl")
    ap.add_argument("--feature", "-f", help="Show details for a CPT feature (e.g., IR6, P, I, D)")
    ap.add_argument("--export", "-e", metavar="OUTDIR", help="Export all CPTs to CSV into OUTDIR")
    ap.add_argument("--demo", action="store_true", help="Run a tiny demo update with fake readings")
    args = ap.parse_args()

    root = find_project_root()
    model, model_path = load_model(root)
    print(f"[ok] Loaded model: {model_path}")

    prior = model["prior"]
    cpts  = model["cpts"]

    summarize_prior(prior)
    list_features(cpts)

    if args.feature:
        show_feature(cpts, args.feature)

    if args.export:
        export_csv(cpts, Path(args.export))

    if args.demo:
        # build a minimal fake evidence vector from common features present
        # pick first few IR features (IR1..IR9) if available
        ir_feats = [k for k in cpts.keys() if k.upper().startswith("IR")]
        ir_feats = sorted(ir_feats)[:9]
        # just pick median-ish bin 5 for demo
        readings = {feat: 5 for feat in ir_feats}
        post, pdoor, pred = demo_single_update(model, readings, pid_obs=(2,0,1))
        print("\n[DEMO] Example posterior (top 6):")
        for k,v in sorted(post.items(), key=lambda kv: kv[1], reverse=True)[:6]:
            print(f"  {k:<16} {v:.4f}")
        print(f"  p(door)= {pdoor:.4f},  pred= {pred}")

if __name__ == "__main__":
    main()
