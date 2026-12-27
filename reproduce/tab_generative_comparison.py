"""Table S-tab:generative_comparison: representative generative approaches for fingerprint synthesis, compiled from
the cited papers (no computation; citation keys of the manuscript's bibliography in brackets).
"""
import json
import os

HEADER = ['Method', 'Sample type', 'Model architecture', 'Identity preservation', 'Multi-material strategy', 'Conditioning input', 'TSTR PAD evaluation']
ROWS = [
    ['SFinGe [cappelli2002synthetic]', 'Bona fide', 'Handcrafted filter bank', 'Mathematical model', 'N/A', 'Singularity points', 'N/A'],
    ['PrintsGAN [engelsma2022printsgan]', 'Bona fide', 'Multi-stage GAN', 'Learned latent z_id', 'N/A', 'Random noise', 'N/A (Matching only)'],
    ['FPGAN-Control [shoshan2024fpgan]', 'Bona fide', 'StyleGAN2 + identity/appearance losses', 'Disentangled identity latent', 'N/A', 'Identity and appearance latents', 'N/A (Matching only)'],
    ['GenPrint [grosz2024universal]', 'Bona fide', 'Latent Diffusion (ControlNet)', 'Yes', 'N/A', 'Learned ridge silhouette + text + VGG style', 'N/A (Matching only)'],
    ['Pan et al. [pan2026identity]', 'Contactless bona fide', 'Latent Diffusion (ControlNet)', 'Yes', 'N/A', 'Deterministic binary map', 'N/A'],
    ['UMT [gajawada2019universal]', 'Spoof', 'Style-transfer wrapper', 'Preserves bona fide content', 'One network, spoof exemplars as style', 'Bona fide image + real spoof exemplars', 'No (Augmentation)'],
    ['UMG [chugh2021fingerprint]', 'Spoof', 'AdaIN style wrapper', 'Preserves source patch', 'Pairwise transfer', 'Known real spoofs', 'No (Augmentation)'],
    ['SpoofGAN [grosz2023spoofgan]', 'Live & Spoof', 'Multi-stage texture GAN', 'Synthetic identity; no specified real source', '11 separate networks', 'Random noise z', 'Yes (36.5-56.1 % TDR)'],
    ['Abbas et al. [abbas2026conditional]', 'Live & Spoof', 'StyleGAN3 + CycleGAN', 'Not measured', '8 separate CycleGANs', 'Synthetic live images', 'Yes (52 % Accuracy)'],
    ['Tang et al. [tang2024enhancing]', 'Spoof patches', 'CycleWGAN-GP', 'Implicit (patch translation)', '3 separate models', 'Live patches', 'No (Detector scores only)'],
    ['Proposed', 'Spoof', 'SPADE Generator', 'Yes, measured', '1 model (7 combinations)', '4-channel geometric map', 'Yes (AUC & APCER)'],
]

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/tab_generative_comparison.json"); out = ap.parse_args().out
    for r in ROWS:
        print(" | ".join(r))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump([dict(zip(HEADER, r)) for r in ROWS], open(out, "w"), indent=1)
