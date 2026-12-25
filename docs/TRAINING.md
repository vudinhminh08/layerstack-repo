# Generator training

```bash
python scripts/build_b.py --livdet2015 <LivDet2015> --out data/b            # B of every live capture + real spoof pool
for s in 20261004 20261005 20261006; do
  python -m spoofgen.train --b-dir data/b --seed $s --steps 30000 --out runs/generators/g_$s
done
```

The paper uses `ckpt_020000.pt` of each seed (`--steps 20000` gives the same checkpoint; 30,000 steps are needed for
the checkpoint curve of Table S-tab:steps). Checkpoints are written every 2,500 steps and hold the EMA weights used for
every result.

| Setting | Value |
|---|---|
| Generator input | B, 4 channels (support, confidence, B_cos, B_sin), stored in float16 |
| Optimizer | Adam, lr 2e-4 (constant), betas (0.5, 0.999), for G and D |
| Batch | 2 live images; each draws a code of the same sensor uniformly and an unpaired real spoof of that code |
| Objective | L_G = L_adv + 10 L_struct (hinge); L_D hinge; summed over the two discriminator scales |
| Structural loss | 8 even Gabor kernels (21 x 21, period 10 px, sigma 5.5 px, aspect 0.6); each response map divided by its maximum absolute value; mean absolute difference over the support and the 8 orientations between G(B, m) and the ridge image decoded from B mapped to [-1, 1] |
| EMA | decay 0.999 |
| Noise | the D step and the G step draw independent noise samples |

## Input variants and per-sensor generators

- Image-input variant and binary-map input: `--input-dir <dir>` with one array per training live image
  (`spoofgen.sources.generator_input("image" | "binary", ...)`); the structural loss still uses the ridge image decoded
  from B. The image + mask arm renders the masked image with the image-input generators (no separate training).
- Digital Persona and Hi Scan: one generator per sensor on its own B directory (`scripts/build_b.py --sensors Digital_Persona --exclude-subjects ...`; the four training materials of the
  sensor, two validation subjects held out), same recipe and seeds.

## Rendering

`spoofgen.generator.render(G, B, code, seeds)` renders spoofs with per-image noise seeds
`noise_seed(finger, material)`; `to_uint8` converts them to 8-bit images with dark ridges (255 - floor((x + 1) 127.5)).
For TSTR, `scripts/render_sets.py` renders one spoof per selected source and domain.
