# Part 6: the floor test. Predictions (written 26 December 2026, before any run)

## Question
Part 5 found that a local head's score kernel is a recency bump on a broad floor. A reading from Antti's moiré work, passed on by the second Claude session: a head's score is a sum of cosines, one per rotary pair. A pair whose wavelength is longer than the context barely turns across it, so it acts as content, not as a clock. If so:
- the clock (the recency bump) is carried only by the pairs that turn within the context;
- the floor is what the slow pairs plus the averaged-out fast pairs leave behind;
- once the context grows past a slow pair's wavelength, that pair starts acting as a clock too.

## Setup
- Models: Qwen3-1.7B (64 pairs per head, base 1e6) and SmolLM2-1.7B (32 pairs, base 130,000).
- Text: 6 of the long papers from SurpriseClock/data. Context length L ∈ {64, 1024} tokens, taken from the start of each text.
- Each head's attention is recomputed from its captured queries and keys, as in part 5, for the last 16 queries. The model's own attention must be reproduced (self-check).
- Pair i has wavelength λ_i = 2π/inv_freq_i. "Freezing" a set of pairs means giving them angle 0 for every token (no rotation) while the other pairs rotate as normal.
  - Qwen: 11 pairs turn within 64 tokens, 24 within 1,024. SmolLM2: 7 and 14.
- Conditions at each L:
  - full
  - **slow frozen** (pairs with λ > L)
  - **fast frozen** (pairs with λ ≤ L)
  - at L = 1024 only: **band frozen** (64 < λ ≤ 1024)
- Heads: part 4's local heads (local mask, attention mass ≥ 0.2). Results for all heads are reported as description, not prediction.
- Position 0 (the attention sink) is left out and each distribution renormalised.
- Measures:
  - total-variation distance (TV) from full;
  - recency mass (offsets 1–4);
  - at L = 1024, far flatness: mean probability per key at offsets 512–1023 divided by that at offsets 128–511.

## Predictions (local heads, medians)
1. **Slow pairs are content.** Freezing the pairs with λ > L changes attention little: median TV < 0.10 at L = 64 and at L = 1024.
2. **Fast pairs are the clock.** Freezing the pairs with λ ≤ L removes recency: retained recency mass (frozen / full) < 0.2 at both lengths.
3. **The floor moves once the context passes a pair's wavelength (moiré prediction).** At L = 1024, freezing just the band 64 < λ ≤ 1024 changes attention: median TV > 0.10.
   - Stated against it, my own expectation: local heads look only a few tokens back, so this band hardly matters to them (TV < 0.10). One of the two readings fails.
4. **The floor is flat (the dilution reading of SurpriseClock).** At L = 1024 the far-flatness ratio lies between 0.67 and 1.5: a key 900 tokens back gets about the same share as one 200 back. Every added key then costs the same, which is why compressing positions could not help.
