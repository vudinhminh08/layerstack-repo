# Identity-Preserving Multi-Material Fingerprint Spoof Generation with Reduced Sensitivity to the Finger Source

Code accompanying the manuscript of the same title (under review). It contains the method, the evaluation protocols
and one script per table of the paper and its supplementary material.

**Availability.** As stated in the paper's *Data and Code Availability* section, the code and the experiment
scripts are available in this repository (https://github.com/vudinhminh08/layerstack-repo), with the summary results in
`results/` (one JSON per table, as written by its script, without the per-run values). The split and subject lists
and the per-run results behind every table are available from the corresponding author upon reasonable request;
generator checkpoints are shared only under a research-use agreement. No fingerprint image, generated spoof or
per-image biometric data is included here.

## Method in brief

- **Representation B** (`spoofgen/extractor.py`). A closed-form extractor with no learned parameters encodes a
  grayscale fingerprint (500 ppi, 512 x 512, ridges high) into four channels: ridge support `B_supp`, confidence
  `B_conf` (coherence, halved where the local ridge frequency is outside 0.8 f_min ... 1.25 f_max), and the spiral-phase
  channels `B_cos = p_c cos(psi)`, `B_sin = p_c sin(psi)`, each multiplied by the support. All parameters derive from the
  admissible ridge period of 0.40-0.65 mm (Table S-tab:extractor).
- **Generator G** (`spoofgen/generator.py`). One SPADE generator conditioned on B and a learned 64-d code of the
  sensor-material combination renders a one-channel spoof for all seven combinations (3.41 M parameters). Learned-scale
  noise is injected at the two finest decoder levels.
- **Training** (`spoofgen/train.py`, `spoofgen/losses.py`). A two-scale projection PatchGAN with spectral normalization
  sees G(B, m) and unpaired real spoofs of combination m (hinge losses); a structural loss compares 8-orientation Gabor
  responses of G(B, m) and of the ridge image decoded from B inside the support. Adam 2e-4 (0.5, 0.999), batch 2,
  EMA 0.999, 20,000 steps, three seeds (20261004-20261006).
- **Evaluation.** Train-on-Synthetic, Test-on-Real with a MoSFPAD-inspired detector (`spoofgen/pad/`), hierarchical
  bootstrap over generator seeds, detector runs and subjects (`spoofgen/stats.py`), FLARE and BOZORTH3 identity
  (`spoofgen/identity.py`), KID/FID/PRDC (`spoofgen/fidelity.py`), copying (`spoofgen/copying.py`).
- **Finger sources** (`spoofgen/sources.py`, `spoofgen/model_identities.py`): LivDet2015 training live images, FVC2004
  DB1_A/DB2_A/DB3_A, SFinGe, and identities built from a geometric ridge model.
- **Comparisons**: the per-material CycleGAN of Abbas et al., released and retrained (`spoofgen/baselines.py`); an
  image-input variant and the image + mask arm; a binary ridge map input (`spoofgen/sources.py`); direct rendering from B
  (`spoofgen/direct.py`); the compact embedding reader of B (`spoofgen/reader.py`).

## Repository layout

| Path | Content |
|---|---|
| `spoofgen/` | the method and the evaluation protocols |
| `scripts/` | data preparation (`build_b.py`, `build_pad_sets.py`), rendering (`render_sets.py`), extractor timing |
| `reproduce/` | one script per table; each prints the table and writes `results/<table>.json` (`tab_extractor.py` only prints the extractor settings) |
| `results/` | summary results of the paper: one JSON per table (medians, intervals, differences, rates; per-run values removed) |
| `tests/` | unit tests (`python -m pytest tests`) |
| `docs/` | setup, data, training and the table-to-script map |
| `environment/` | Python requirements |

## Getting started

1. Environment and external tools: [docs/SETUP.md](docs/SETUP.md).
2. Datasets and their expected layout: [docs/DATA.md](docs/DATA.md).
3. Compute B and the image sets: `python scripts/build_b.py ...`, `python scripts/build_pad_sets.py ...`.
4. Train the generators: [docs/TRAINING.md](docs/TRAINING.md).
5. Reproduce a table: [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Licence and citation

The licence and the citation will be added at publication. Third-party code
is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
