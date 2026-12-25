"""Train the generator (Section III-D; Section IV-A; Supplementary "Generator training").

  python -m spoofgen.train --b-dir <B directory> --seed 20261004 --out runs/g1

Adam (lr 2e-4, betas 0.5 and 0.999, constant), batch 2, L_G = L_adv + 10 L_struct, EMA of G with decay 0.999.
Each step draws a batch of training live images (their precomputed B), a code of the same sensor for each, and
random unpaired real spoofs of those codes for D. Checkpoints every 2,500 steps; the paper uses step 20,000 of the
three seeds 20261004, 20261005 and 20261006.

Training requires a GPU; `--smoke N` runs N steps on the CPU to check the pipeline.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import LiveBDataset, SpoofPool, collate, load_vocab
from .generator import Generator, build_discriminator, to_uint8
from .losses import StructuralLoss, d_hinge, g_adversarial


def make_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--w-struct", type=float, default=10.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--sample-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261004)
    ap.add_argument("--input-dir", default="", help="one-channel generator input (image, image + mask or binary map); "
                    "empty: B (4 channels)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--smoke", type=int, default=0, help="run N steps (CPU allowed) to check the pipeline")
    return ap


def _nonfinite(**losses) -> list[str]:
    return [k for k, v in losses.items() if not bool(torch.isfinite(torch.as_tensor(v)).all())]


def _save(path, G, Gema, D, mats, step, b_ch, input_dir):
    torch.save(dict(G=G.state_dict(), Gema=Gema.state_dict(), D=D.state_dict(), step=step, materials=mats,
                    b_channels=b_ch, input_dir=input_dir), path)


def main(argv=None) -> None:
    a = make_parser().parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.smoke:
        raise SystemExit("no GPU: use --smoke N to check the pipeline on the CPU")

    pool = SpoofPool(a.b_dir, "Training", load_vocab(a.b_dir))
    mats = pool.materials
    ds = LiveBDataset(a.b_dir, "Training", mats, input_dir=a.input_dir or None)
    b_ch = 1 if a.input_dir else 4
    dl = DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    collate_fn=collate, persistent_workers=a.workers > 0)

    G = Generator(len(mats), b_ch=b_ch).to(dev)
    D = build_discriminator(len(mats)).to(dev)
    Gema = copy.deepcopy(G).eval()
    for p in Gema.parameters():
        p.requires_grad_(False)
    struct = StructuralLoss(n_orient=8, period_px=10.0).to(dev)
    oG = torch.optim.Adam(G.parameters(), a.lr, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), a.lr, betas=(0.5, 0.999))

    info = dict(materials=mats, n_live=len(ds), n_spoof={m: len(pool.by_mat[m]) for m in mats}, args=vars(a),
                device=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", start=time.strftime("%F %T"))
    json.dump(info, open(f"{a.out}/RUN_INFO.json", "w"), indent=2)

    total = a.smoke or a.steps
    step, t0, it, hist = 0, time.time(), iter(dl), []
    while step < total:
        try:
            B, sup, ridge, mid, mnames = next(it)
        except StopIteration:
            it = iter(dl)
            continue
        B, sup, ridge, mid = B.to(dev), sup.to(dev), ridge.to(dev), mid.to(dev)
        real = pool.sample_batch(mnames).to(dev, non_blocking=True)

        # D step (the generated image uses its own noise sample, independent of the G step)
        with torch.no_grad():
            fake = G(B, mid)
        lD = d_hinge(D(real, mid), D(fake.detach(), mid))
        if _nonfinite(lD=lD):
            raise SystemExit(f"non-finite D loss at step {step + 1}")
        oD.zero_grad(set_to_none=True); lD.backward(); oD.step()

        # G step
        fake = G(B, mid)
        l_adv = g_adversarial(D(fake, mid))
        l_struct = struct(fake, ridge, sup)
        lG = l_adv + a.w_struct * l_struct
        if _nonfinite(l_adv=l_adv, l_struct=l_struct):
            raise SystemExit(f"non-finite G loss at step {step + 1}")
        oG.zero_grad(set_to_none=True); lG.backward(); oG.step()

        with torch.no_grad():
            for pe, pg in zip(Gema.parameters(), G.parameters()):
                pe.mul_(a.ema).add_(pg, alpha=1 - a.ema)
            for be, bg in zip(Gema.buffers(), G.buffers()):
                be.copy_(bg)

        step += 1
        if step % 100 == 0 or step == 1:
            r = dict(step=step, l_D=float(lD.detach()), l_adv=float(l_adv.detach()), l_struct=float(l_struct.detach()),
                     s_per_step=(time.time() - t0) / step)
            hist.append(r)
            print("  %(step)6d  L_D=%(l_D)+.3f  L_adv=%(l_adv)+.3f  L_struct=%(l_struct).4f  %(s_per_step).3fs/step" % r,
                  flush=True)
        if step % a.sample_every == 0 or step == total:     # sample image (draws one noise sample)
            with torch.no_grad():
                im = to_uint8(Gema(B, mid)[0, 0].clamp(-1, 1))
            import cv2
            cv2.imwrite(f"{a.out}/sample_{step:06d}.png", im)
        if step % a.ckpt_every == 0 or step == total:
            _save(f"{a.out}/ckpt_{step:06d}.pt", G, Gema, D, mats, step, b_ch, a.input_dir)
            json.dump(hist, open(f"{a.out}/loss_history.json", "w"))

    json.dump(hist, open(f"{a.out}/loss_history.json", "w"))
    info["end"] = time.strftime("%F %T"); info["steps_run"] = step
    json.dump(info, open(f"{a.out}/RUN_INFO.json", "w"), indent=2)
    print("done", step, "steps", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
