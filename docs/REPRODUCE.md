# Reproducing the tables

Every script in `reproduce/` prints its table and writes `results/<name>.json`. PAD tables read the `predictions.csv`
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

The retrained and released CycleGAN arms are rendered with `spoofgen.baselines.translate` on the same sources and
trained the same way (`--arm abbas_retrained`, `--arm abbas_released`). The retrained models come from
`scripts/train_cyclegan.py --code <code>` (one per material; `--live-list` takes the paper's live selection).

## Other workflows

- **LivDet2013** (`spoofgen/pad/livdet2013.py`): `build_official(<root>, data/pad13_official)` and
  `build_resplit(data/pad13_official, data/pad13_resplit)`, then `write_floor(<dir>)`; `scripts/render_sets.py --pad <dir>`
  renders the 1,000 sources (captures, encoded on the fly); detectors use `--live-sets cm13
  --codes cm_bodydouble,cm_ecoflex,cm_playdoh` (ceiling: `--arm real --codes cm13_bodydouble,cm13_latex,cm13_playdoh,cm13_woodglue`).
- **Digital Persona and Hi Scan** (`spoofgen/pad/dp_hs.py`): `choose_validation` gives the two validation subjects;
  `scripts/build_b.py --sensors Digital_Persona --exclude-subjects <s1>,<s2>` (and `Hi_Scan`, read at 1000 ppi) builds the
  B directory of each sensor; `build_sets` writes the image sets (training, validation and testing live sets, real
  training spoofs without the validation subjects, disjoint TSTR sources and the floor). One detector pools the eight
  domains: `--live-sets dp,hs --codes dp_ecoflex,...,hs_woodglue`.
- **Fidelity cells**: `scripts/fidelity_cells.py` (KID, FID, PRDC on Inception features) for every arm and code; our arm is
  the median over the generator seeds. For S-tab:image_input the reference is the real *training* spoofs.
- **Sensor classifier**: `spoofgen.sensor_classifier.cross_fitted_scores` writes the score arrays read by
  `tab_sensor_signature.py`.
- **Reader of B**: `spoofgen.reader.train` and `spoofgen.reader.evaluate` on the aligned inputs (`aligned_b`) give the TMR
  per protocol; the corpus manifests and pair lists are inputs.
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
| S-tab:bozorth3 | `tab_bozorth3.py` | MINDTCT minutiae of queries and galleries |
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
| S-tab:generative_comparison | — | literature comparison compiled from the cited papers (no computation) |
| fig:architecture_pipeline, fig:qualitative, S-fig:representation | `figures.py identity` | model-built identity k = 153, first generator seed; the pipeline diagram is drawn by hand |
| Copying (Section IV-D, S-VII) | `copying_summary.py` | `spoofgen.copying` on the training-set spoofs |

## Statistics

`spoofgen/stats.py` implements the intervals of every PAD table: 2,000 resamples of generator seeds (whole groups),
detector runs within each drawn seed, and test subjects (live and spoof subjects separately). The bootstrap seeds used by
each script are those of the paper (medians and intervals: 1 for our arm, 2 for single-generator arms, 3 for
differences; 5 for the APCER differences of LivDet2013; 11 for the source contrast).

## Notes on the manuscript version

- S-tab:resnet: the intervals printed by `tab_resnet.py` resample generator seeds as whole groups, as described in the
  supplement. The intervals in the current manuscript version were computed with an earlier resampling routine; the
  medians and every count stated in the text are the same.
- S-tab:source_identity: the thresholds are those of the runs behind the published numbers (impostor pairs of the same
  score matrix; see the script's docstring).
