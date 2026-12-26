# Part 3: a pretrained language model, no training (predictions written 26 December 2026, before running)

## Idea
For a pure clock, "train slow, test at normal speed" is the same as "train at normal speed, test fast". So a pretrained model can be probed without any training: multiply every rotary frequency by s at inference. A circuit keyed to position should move: a pattern learned at offset k appears at offset k/s. A circuit keyed to content should stay on its target.

## Model and measurements
Qwen3-1.7B (28 layers x 16 heads, rotary base 1e6, already on disk), CPU, attention weights read directly. s in {0.67, 0.8, 1, 1.25, 1.5}.
- **Positional heads**: on sequences of random tokens (no repeats, nothing to match), average each head's attention by offset from the query (queries in the second half). A head counts as positional if at s = 1 it puts over half its attention on one fixed offset k between 1 and 8. Readout: the peak offset of its attention profile, with parabolic interpolation.
- **Induction heads**: on a random 50-token sequence repeated twice, a head counts as an induction head if at s = 1 it puts over 30% of its attention on the token after the earlier copy of the current token (distance 49 back). Readout: the attention-weighted mean position, relative to that target, within +/-5 tokens of it.
- **Behaviour**: top-1 accuracy at predicting the second copy (induction), per s.
- **Control (Gemini's)**: scale only the low-frequency rotary pairs (wavelength over 64 tokens), leave the fast pairs untouched.

## Predictions
1. Positional heads move: peak offset ~ k/s for all-band scaling, within 0.3 tokens on average over heads and s values.
2. Induction heads stay on their target: mean shift under 0.5 tokens at every s, though their attention strength may fall.
3. Low-band-only scaling barely moves the short-offset positional heads: their shift is under a quarter of the all-band shift, because short offsets are read from the fast pairs.
4. Behaviour: induction accuracy at s = 0.8 and 1.25 within 15 points of s = 1; worse at 0.67 and 1.5.
If (1) fails, the probe does not read clocks in a real model; if (2) fails, it cannot separate content from clock there.
