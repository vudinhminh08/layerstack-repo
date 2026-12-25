"""Table S-tab:extractor: fixed parameters of the closed-form extractor at 500 ppi, read from the code."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from spoofgen import _phase, _ridge  # noqa: E402

p_lo, p_hi = _ridge.ridge_period_px(500.0)
blk = max(8, int(round(p_hi)))
print(f"Ridge period: {_ridge.RIDGE_PERIOD_MM[0]:.2f}-{_ridge.RIDGE_PERIOD_MM[1]:.2f} mm ({p_lo:.1f}-{p_hi:.1f} px); "
      f"f_min = 1/{p_hi:.1f}, f_max = 1/{p_lo:.1f} cycles/px")
print(f"Support mask: local std in {blk} x {blk} window > 0.35 x mean std; closing and opening with {blk} x {blk} kernel")
print(f"Orientation, coherence: Sobel gradients; structure tensor averaged in {blk} x {blk} blocks, Gaussian sigma = {2 * blk / 3:.1f} px")
print(f"Ridge frequency: autocorrelation of the ridge-normal projection in {2 * blk} x {2 * blk} patches, sub-pixel peak, "
      f"Gaussian sigma = {2 * blk / 3:.1f} px")
print(f"Phase bands: {_phase.N_FREQ_BANDS} bands, centres geometric in [f_min, f_max], raised-cosine annulus of half-width "
      f"{_phase.BAND_REL_WIDTH} f0")
print("Amplitude compression: p_c = tanh(A / (median_support(A) + 1e-6)); every channel multiplied by B_supp")
