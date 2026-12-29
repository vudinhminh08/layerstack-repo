# Identity-Preserving Multi-Material Fingerprint Spoof Generation with Reduced Sensitivity to the Finger Source

Code of the manuscript of the same title (under review).

**Purpose.** Physical spoofs are costly to cast, so presentation attack detection (PAD) rarely sees many materials and
fingers. This repository renders spoof images of a given finger for several sensor-material combinations: a closed-form
extractor encodes the finger as a four-channel ridge map **B**, and one shared SPADE generator renders B as a spoof of
the chosen material. The spoofs keep the identity of the source finger (FLARE matching) and train PAD detectors that
are tested on real spoofs (Train on Synthetic, Test on Real).

![Architecture](docs/figures/architecture.png)

*Spoof synthesis, generator training and evaluation. B holds ridge support, confidence and the weighted cosine and sine
of the ridge phase; the material code selects the sensor-material combination.*

![Generated spoofs](docs/figures/samples.png)

*One source finger rendered for six combinations. The source is a model-built identity (`spoofgen/model_identities.py`),
not a person's fingerprint.*

## Reproduce

```bash
pip install -r environment/requirements.txt && python -m pytest tests     # setup: docs/SETUP.md
python scripts/build_b.py --livdet2015 $LIVDET15 --out data/b             # data: docs/DATA.md
for s in 20261004 20261005 20261006; do                                    # three generator seeds
  python -m spoofgen.train --b-dir data/b --seed $s --steps 20000 --out runs/generators/g_$s; done
python scripts/build_pad_sets.py --livdet2015 $LIVDET15 --b-dir data/b --out data/pad
python scripts/render_sets.py --pad data/pad --ckpt runs/generators/g_20261004/ckpt_020000.pt --arm ours_g1
python -m spoofgen.pad.train --data data/pad --arm ours_g1 --seed 1 --out runs/ours_g1/s1   # seeds 1-10, g1-g3
python reproduce/tab_tstr_main_results.py --runs runs                      # one script per table
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) maps every table and figure of the paper to its script and inputs;
[docs/TRAINING.md](docs/TRAINING.md) lists the training settings. `results/` holds the summary results of the paper,
one JSON per table (per-run values removed).

| Path | Content |
|---|---|
| `spoofgen/` | extractor, generator, training, PAD and identity protocols, statistics |
| `scripts/` | data preparation, rendering, baselines, score writers |
| `reproduce/` | one script per table and figure |
| `results/` | summary results, one JSON per table |
| `tests/`, `docs/`, `environment/`, `tools/` | unit tests, documentation, requirements, SourceAFIS runner |

## Data and availability

LivDet2015, LivDet2013, FVC and NIST datasets are obtained from their providers. Apart from the two illustrative figures
above (a model-built identity), no fingerprint image, generated spoof or per-image biometric data is included here. The split and subject lists and the per-run results are available from
the corresponding author upon reasonable request; generator checkpoints are shared only under a research-use agreement.

## Licence and citation

Copyright (c) 2026 Vu Dinh Minh. No licence is granted yet; a licence and the citation will be added at publication. Third-party code keeps its own licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
