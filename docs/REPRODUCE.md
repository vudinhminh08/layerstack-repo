# Reproducing the tables

Every table script in `reproduce/` prints its table and writes `results/<name>.json` (`tab_extractor.py` only prints the
settings read from the code). PAD tables read the `predictions.csv`
of detector runs (`python -m spoofgen.pad.train ... --out runs/<arm>/s<k>`); a `--layout` JSON can point each arm to
another location. Identity tables read FLARE score matrices (`spoofgen.identity.run_flare`, saved with `numpy.savez` as
`mat`, `qn`, `gn`). Labels refer to the manuscript (no prefix) and the supplementary material (S-).

## Workflow of a TSTR table

```bash
python scripts/build_b.py --livdet2015 $LIVDET15 --out data/b
python scripts/build_pad_sets.py --livdet2015 $LIVDET15 --b-dir data/b --out data/pad
python scripts/render_sets.py --pad data/pad --ckpt runs/generators/g_20261004/ckpt_020000.pt --arm ours_g1   # g2, g3 likewise
for k in 1 2 3; do for s in $(seq 1 10); do
  python -m spoofgen.pad.train --data data/pad --arm ours_g$k --seed $s --out runs/ours_g$k/s$s; done; done
for s in $(seq 1 10); do
  python -m spoofgen.pad.train --data data/pad --arm live --seed $s --out runs/floor/s$s
  python -m spoofgen.pad.train --data data/pad --arm real --seed $s --out runs/ceiling/s$s; done
python reproduce/tab_tstr_main_results.py --runs runs
```

The retrained and released CycleGAN arms are rendered on the same sources by `scripts/render_baseline.py --arm
abbas_retrained --checkpoints runs/cyclegan/checkpoints` (or `--arm abbas_released --weights <JSON {code: G_A file}>`)
and trained the same way. The retrained models come from `scripts/train_cyclegan.py --code <code> --live-list <file>`
(one per material; the live list of the paper is part of the split lists available on request).

## Other workflows

- **LivDet2013** (`spoofgen/pad/livdet2013.py`): `build_official(<root>, data/pad13_official)` and
  `build_resplit(data/pad13_official, data/pad13_resplit)`, then `write_floor(<dir>)`; `scripts/render_sets.py --pad <dir>`
  renders the 1,000 sources (captures, encoded on the fly) and `scripts/render_baseline.py --pad <dir> --arm
  abbas_retrained --checkpoints ...` translates them with the retrained baseline; detectors use `--live-sets cm13
  --codes cm_bodydouble,cm_ecoflex,cm_playdoh` (ceiling: `--arm real --codes cm13_bodydouble,cm13_latex,cm13_playdoh,cm13_woodglue`).
- **Digital Persona and Hi Scan** (`spoofgen/pad/dp_hs.py`): `choose_validation` gives the two validation subjects;
  `scripts/build_b.py --sensors Digital_Persona --exclude-subjects <s1>,<s2>` (and `Hi_Scan`, read at 1000 ppi) builds the
  B directory of each sensor; `python -m spoofgen.pad.dp_hs --livdet2015 <root> --b-dp <dir> --b-hs <dir> --out <pad>`
  writes the image sets (training, validation and testing live sets, real training spoofs without the validation
  subjects, disjoint TSTR sources and the floor) and `sources_dp.json`, `sources_hs.json`; each sensor's generator renders
  its own sources: `scripts/render_sets.py --pad <pad> --sources <pad>/sources_dp.json --ckpt <dp generator> --arm
  ours_g1` (and the same for hs). One detector pools the eight
  domains: `--live-sets dp,hs --codes dp_ecoflex,...,hs_woodglue`.
- **Other finger sources**: `scripts/source_sets.py fvc|sfinge|model` writes the source lists ([noise key, source] per
  code); `scripts/render_sets.py --sources <file>` renders them (`--input-kind image_mask` with an image-input generator
  for the image + mask arm). Arms are laid out as `sources/<arm>_<src>_g<k>` for `tab_sources.py` and
  `tab_sfinge_model.py`, which require three generator seeds x ten detector runs.
- **Fidelity cells**: `scripts/fidelity_cells.py` (KID, FID, PRDC on Inception features) on the rendered sets
  (`spoof_Testing_<code>.npy` as reference, the `synth_<arm>_<code>.npy` of each arm; each set is first written as 8-bit
  PNGs, dark ridges, in set order) for every arm and code, then
  `scripts/fidelity_table_input.py` (our cell = median over the generator seeds; AUC from `tab_tstr_main_results.json`)
  writes the cells of `tab_fidelity.py`. For S-tab:image_input the reference is the real *training* spoofs.
- **Sensor classifier**: `scripts/sensor_scores.py` prepares the real FVC2004 DB1_A/DB2_A impressions, runs
  `spoofgen.sensor_classifier.cross_fitted_scores` on the rendered sets and writes the `scores.npz` of
  `tab_sensor_signature.py`.
- **Reader of B**: `spoofgen.reader.train` on the aligned inputs (`aligned_b`); `scripts/reader_scores.py` writes the
  pair scores of each reader seed on each set and `scripts/matcher_scores.py` those of BOZORTH3 (NBIS 5.0.0) and
  SourceAFIS 3.18.1 (runner in `tools/sourceafis`) on the same pairs (`spoofgen.matchers.set_pairs`), as
  `<set>__<system>__seed<s>.npz`; `scripts/representation_input.py` assembles them into the input of
  `tab_representation_identity.py`, including the paired difference B - raw image.
- **Figures**: `reproduce/figures.py tstr | fid_auc | coverage | identity`.

## Table map

| Table | Script | Arms / inputs |
|---|---|---|
| tab:livdet13 (main and S-), S-tab:apcer13 | `tab_livdet13.py` | LivDet2013 re-split and official split (`spoofgen.pad.livdet2013`); ours x 3, floor, retrained baseline, real spoofs |
| S-tab:tstr_main_results (= tab:tstr_full), S-fig:tstr | `tab_tstr_main_results.py` | ours x 3, floor, ceiling, retrained and released baselines |
| S-tab:apcer | `tab_apcer.py` | as above |
| S-tab:resnet | `tab_resnet.py` | `--backbone resnet50`, 5 detector seeds |
| S-tab:dp_hs | `tab_dp_hs.py` | generators retrained per sensor; live validation sets scored as `val_live` |
| S-tab:fewreal | `tab_fewreal.py` | `--arm real --real-fraction 0.1 --subset-seed 0` (10 % real), `--arm <synthetic> --with-real --real-fraction 0.1` (10 % real + synthetic) |
| tab:identity_main, S-tab:flare_identity_results, S-tab:paired_tmr, S-fig:coverage | `tab_identity_main.py` | FLARE scores of ours x 3, real spoofs, live impostor pairs |
| S-tab:bozorth3 | `tab_bozorth3.py` | MINDTCT minutiae of queries and galleries; impostor galleries of the real spoofs (`--real-impostors`, available on request) |
| tab:sources, S-tab:source_sensor | `tab_sources.py` | spoofs from FVC2004 DB1_A/DB2_A/DB3_A, SFinGe, model-built identities; image + mask |
| S-tab:source_contrast | `tab_source_contrast.py` | DB1_A to DB2_A / DB3_A, ours vs image + mask (or `--other binary`) |
| S-tab:source_identity | `tab_source_identity.py` | FLARE scores of FVC2004 impressions (DB3_A at 512 ppi) |
| S-tab:sensor_signature | `tab_sensor_signature.py` | scores of the cross-fitted ResNet-18 sensor classifier (`spoofgen.sensor_classifier`) |
| S-tab:sfinge, S-tab:model_identity | `tab_sfinge_model.py` | SFinGe: ours, image, image + mask; model-built identities vs floor |
| S-tab:binary_map | `tab_binary_map.py` (fidelity), `tab_source_contrast.py --other binary`, `tab_identity_main.py --other binary` | binary-map generators (`--input-dir`) |
| S-tab:per_material | `tab_per_material.py` | per-material detectors (`--codes <code>`): ours, direct rendering (`spoofgen.direct`), floor |
| S-tab:image_input | `tab_image_input.py` | FLARE scores on FVC2004 fingers, FID of ours and the image-input variant |
| S-tab:fvc_pad | `tab_fvc_pad.py` | spoofs from 200 FVC2004 fingers, ours vs image |
| S-tab:fidelity_vs_utility, tab:fid28, S-fig:fid_auc | `tab_fidelity.py` | FID, KID, PRDC (Inception features) and AUC of 28 cells |
| S-tab:steps, tab:steps | `tab_steps.py` | FLARE scores of CrossMatch Play-Doh spoofs on the training fingers for 12 checkpoints x 3 seeds |
| S-tab:cost, S-tab:abbas_runs | `tab_cost.py`, `scripts/benchmark_extractor.py` | training logs and receipts; CPU timing of the extractor |
| S-tab:livdet_split | `tab_livdet_split.py` | LivDet2015 directories |
| S-tab:representation_identity | `tab_representation_identity.py` | evaluation results of the reader of B (`spoofgen.reader`), the raw-image reader, BOZORTH3, SourceAFIS |
| S-tab:extractor | `tab_extractor.py` | parameters read from `spoofgen/_ridge.py`, `_phase.py` |
| S-tab:generative_comparison | `tab_generative_comparison.py` | literature comparison compiled from the cited papers (no computation) |
| fig:architecture_pipeline, fig:qualitative, S-fig:representation | `figures.py identity` | model-built identity k = 153, first generator seed; the pipeline diagram is drawn by hand |
| Copying (Section IV-D, S-VII) | `copying_summary.py` | `spoofgen.copying` on the training-set spoofs |

## Summary results

`results/<script name>.json` holds the output of each table script for the paper (`tab_identity_main_binary.json`: the
binary-map comparison, `tab_identity_main.py --other binary`). The lists of per-run values (`"runs"`) are removed; they
are part of the per-run results available on request. `tab_extractor.py` writes no file, and `tab_cost.py` needs the
timing receipts of the training runs, which are not included.

## Statistics

`spoofgen/stats.py` implements the intervals of every PAD table: 2,000 resamples of generator seeds (whole groups),
detector runs within each drawn seed, and test subjects (live and spoof subjects separately). Each script fixes the
bootstrap seeds with which the paper's intervals were computed (the `seed=` arguments of its `stats` calls); they differ
between tables and arms, and another seed moves the interval endpoints by Monte Carlo error.
