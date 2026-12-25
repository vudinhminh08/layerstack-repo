"""Tables S-tab:cost and S-tab:abbas_runs (Supplementary Section S-VIII): parameters and wall-clock training time.

Our generator: parameter count of `spoofgen.generator.Generator` (3.41 M) and seconds per step from loss_history.json
(s_per_step at step 20,000) times 20,000 steps, for each seed. Retrained baseline: parameters of the official CycleGAN
generator (resnet_9blocks, 64 filters, instance norm, no dropout; 11.38 M per material, x 7) and the wall-clock seconds of
each training receipt (200 epochs). Wall-clock times on different, partly shared GPUs: not a controlled benchmark.

  python reproduce/tab_cost.py --ours runs/g1/loss_history.json ... --receipts receipts.json [--cyclegan-root <repo>]
receipts.json: {"<code>": {"wall_seconds": s, "gpu": name, "shared": bool}}
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ours", nargs="+", required=True, help="loss_history.json of the three generator runs")
    ap.add_argument("--receipts", required=True)
    ap.add_argument("--cyclegan-root", default=""); ap.add_argument("--out", default="results/tab_cost.json")
    a = ap.parse_args()
    from spoofgen.generator import Generator
    out = {"ours_params": sum(p.numel() for p in Generator().parameters()), "ours_hours": {}}
    for p in a.ours:
        h = json.load(open(p)); r = next(x for x in h if x["step"] == 20000)
        out["ours_hours"][p] = r["s_per_step"] * 20000 / 3600
        info = os.path.join(os.path.dirname(p), "RUN_INFO.json")      # written next to it by spoofgen.train
        out.setdefault("ours_runs", {})[p] = json.load(open(info)) if os.path.exists(info) else None
    if a.cyclegan_root:
        from spoofgen.baselines import load_generator_a
        import torch  # noqa: F401
        sys.path.insert(0, a.cyclegan_root)
        from models import networks
        g = networks.define_G(3, 3, 64, "resnet_9blocks", "instance", False, "normal", 0.02)
        out["cyclegan_params_per_material"] = sum(p.numel() for p in g.parameters())
    rec = json.load(open(a.receipts))
    out["abbas_hours"] = {k: v["wall_seconds"] / 3600 for k, v in rec.items()}
    out["abbas_runs"] = {k: {"hours": v["wall_seconds"] / 3600, "gpu": v.get("gpu"), "shared": v.get("shared")} for k, v in rec.items()}
    out["abbas_total_hours"] = sum(out["abbas_hours"].values())
    print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if not isinstance(v, dict)}))
    for k, v in out["abbas_runs"].items():
        print(f"  {k:14s} {v['hours']:6.2f} h  {v['gpu']}  shared {v['shared']}")
    for k, v in out["ours_hours"].items():
        ri = out["ours_runs"][k] or {}
        print(f"  ours {os.path.basename(os.path.dirname(k))}: {v:.2f} h  {ri.get('device', ri.get('gpu', '?'))}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
