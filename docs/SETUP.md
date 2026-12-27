# Setup

## Python environment

The results were produced with Python 3.10.20, PyTorch 2.11.0 (CUDA 12.8), NumPy 1.26.4, timm 1.0.28 and
torch-fidelity 0.4.0 on Linux. `environment/requirements.txt` lists the packages.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r environment/requirements.txt
python -m pytest tests          # unit tests (CPU)
```

## Hardware

Generators were trained on one NVIDIA RTX 4070 (12 GB; about 0.57 s per step, 3.2 h for 20,000 steps). Detectors and
FLARE ran on an RTX 4070 or an RTX 5070 Ti. Generator training needs a GPU (`--smoke N` runs N steps on the CPU).

## Determinism

- The extractor, the statistics and every table script are deterministic.
- Generator outputs from a checkpoint are deterministic: noise is drawn from a per-image seed
  `sha256("<finger>|<material>|0|20261016")`.
- Detector training runs with `torch.use_deterministic_algorithms(True)`; the same seed on the same GPU model reproduces
  every prediction.
- FLARE scores are reproducible on the same GPU model; on another device they differ by up to about 5e-3 (in our check,
  no acceptance decision changed).

## External tools

| Tool | Used for | Environment variable |
|---|---|---|
| FLARE (Pan et al., 2025): `infer_FLARE` with the published VotingPose and FDD weights | identity (TMR), pose for the reader | `FLARE_ROOT` |
| NIST NBIS 5.0.0 (`cjpegl`, `mindtct`, `bozorth3`) | BOZORTH3, MINDTCT, the binary ridge map | `NBIS_BIN` |
| junyanz/pytorch-CycleGAN-and-pix2pix, commit 2a7afba | retrained baseline of Abbas et al. | `--cyclegan-root` |
| Released CycleGAN weights of Abbas et al. | released-weights baseline | path argument |
| Official `prdc` 0.2 and `pytorch-fid` (`calculate_frechet_distance`) | PRDC, FID | — |
| SourceAFIS 3.18.1 (Java 11, Maven) | classic matcher of Table S-tab:representation_identity | `tools/sourceafis`: `mvn -q package` gives `target/sourceafis-runner-1.0.jar` (`scripts/matcher_scores.py --jar`) |
