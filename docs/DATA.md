# Data

No fingerprint image, generated spoof, B map or per-image score is distributed. Every dataset must be obtained from its
owner under its licence. The split and subject lists used for the paper are available from the corresponding author
upon reasonable request.

| Dataset | Role | Source |
|---|---|---|
| LivDet2015 GreenBit, CrossMatch | generator training (live images and real training spoofs), TSTR testing, identity | LivDet release agreement |
| LivDet2015 Digital Persona, Hi Scan | Table S-tab:dp_hs | LivDet release agreement |
| LivDet2013 CrossMatch | Table tab:livdet13 (primary test of the frozen configuration) | LivDet release agreement |
| FVC2004 DB1_A, DB2_A, DB3_A, DB4_A; FVC2002 DB4_A; FVC2000 and FVC2002 subsets | finger sources; reader benchmarks | FVC distributions |
| NIST SD301, SD302 | training and testing of the reader of B | NIST |

The LivDet agreement forbids redistribution and requires written approval before publishing images or biometric
features; papers using LivDet must cite the LivDet2009, 2011, 2013 and 2015 competition papers.

## Expected layout

```
<livdet2015>/{Training,Testing}/{GreenBit,CrossMatch,Digital_Persona,Hi_Scan}/{Live,Fake/<material>}/*
<livdet2013>/Training/CrossMatchTrain/{Live,Spoof/<material>}/*, <livdet2013>/Testing/CrossMatchTest/...
<fvc>/FVC2004/Dbs/{DB1_A,DB2_A,DB3_A,DB4_A}/<finger>_<impression>.tif, <fvc>/FVC2002/...
```

## LivDet2015 splits (Table S-tab:livdet_split)

| Split | Sensor | Live (used/total) | Spoofs |
|---|---|---|---|
| Training | GreenBit | 996 / 1,000 | ecoflex, gelatin, latex, wood glue: 250 each |
| Training | CrossMatch | 1,510 / 1,510 | body double 494, ecoflex 498, Play-Doh 481 |
| Testing | GreenBit | 995 / 1,000 | ecoflex, gelatin, latex, liquid ecoflex, RTV, wood glue: 250 each |
| Testing | CrossMatch | 1,500 / 1,500 | body double 300, ecoflex 270, gelatin 300, OOMOO 297, Play-Doh 281 |

Files that cannot be decoded are excluded. Subjects are disjoint between training and testing (GreenBit 10 / 10,
CrossMatch 50 / 50; the GreenBit testing spoofs come from 8 subjects). Generator training, checkpoint selection and
detector training use the training split only.

## Fixed selections

| What | Rule |
|---|---|
| TSTR sources of domain m | N_m training live images of the same sensor (N_m = number of real training spoofs of m), `numpy.random.default_rng(20261003).choice` without replacement over the sorted B files, materials in code order (`spoofgen.pad.data.select_sources`) |
| Identity query per testing finger | its lowest-index capture; gallery = the next decodable capture of the same finger (`spoofgen.identity`) |
| LivDet2013 re-split | subjects of both official splits pooled, sorted, split 50/50 with `default_rng(20261118)`; 1,000 sources from the training live images with `default_rng(20261117)`, round robin over the three CrossMatch codes (`spoofgen.pad.livdet2013`) |
| Retrained baseline training set | all real spoofs of the material and as many live images, given by the paper's live list (`scripts/train_cyclegan.py --live-list`, part of the split lists available on request); the local alternative `--live-rule sha256` orders by `sha256("<cohort>:live\0<path>")` (`spoofgen.baselines`) and does not reproduce the paper's cohort |
| Model-built identities | 200 training live images (100 GreenBit, 100 CrossMatch) drawn with `default_rng(20261216)` give the finger areas, shapes and ridge periods (`spoofgen.model_identities.fit_inputs`) |
| Digital Persona / Hi Scan validation | two subjects per sensor (200 live images) held out from generator and detector training |
