# Part 7: which rotary planes does a clock head write into? Predictions (written 26 December 2026, before any run)

## Question
ClockToContent showed that Qwen3-1.7B's previous-token heads (the clock) feed induction heads, and that induction heads are immune to their own clock. Part 6 showed that a rotary plane whose wavelength is far longer than the context acts as content. Together they suggest a mechanism: a previous-token head writes "the token before" into the residual stream, and the induction head reads it through its key's content planes, the ones that barely turn. This test checks that from the weights. It was suggested in the ResonantHeads critique on hi.txt by both Claude sessions.

## Setup
- Model: Qwen3-1.7B. Heads from part 3 (`results_pretrained.json`):
  - senders: 6 previous-token heads;
  - receivers: 14 induction heads, which fall in 12 key/value groups. Keys are shared per group, so each group is analysed once.
  - Only pairs where the sender's layer comes before the receiver's are used.
- Each sender head's write is its OV map, W_O(head) · W_V(its kv group).
- Each receiver group's key map is diag(k_norm weight) · W_K(group) · diag(input_layernorm weight).
  - Both RMS norms divide by a per-token scalar, which does not change how energy is shared between planes, so this linear map is exact for plane shares.
  - The query map is built the same way, with q_norm.
- **Plane composition.** For rotary plane p (dims p and p+64) of the receiver:

  c_p = ||P_p K' M|| / (||P_p K'|| · ||M||)   (Frobenius norms)

  This is the Elhage et al. 2021 K-composition, resolved by plane and normalised per plane, so a plane with large weights does not win by size alone.
- **Plane classes.** Part 3's context was 178 tokens.
  - clock planes: wavelength ≤ 178 (16 planes);
  - content planes: wavelength > 16 × 178 = 2,848 (35 planes);
  - the middle 13 planes are left out.
- **Content preference** A = mean c_p over content planes / mean c_p over clock planes.
- **Null:** every other head in the same sender layers (0, 1, 2, 15, 20), writing into the same receiver groups. Each previous-token pair is ranked against the other senders of its sender layer into the same receiver group, as a percentile.

## Predictions
0. **Sanity (known since Olsson et al. 2022).** Previous-token heads have higher whole-head K-composition into induction groups than other heads in their layers: median percentile > 75.
1. **Main.** For previous-token → induction K-composition the content preference A_K is above 1 (median over pairs).
2. **Main, against the null.** A_K is higher for previous-token senders than for other senders into the same receivers: median percentile > 75.
3. **Control.** On the query side, previous-token senders show no such special preference: median A_Q percentile ≤ 75. The induction query reads the current token, which no previous-token head is needed for.
