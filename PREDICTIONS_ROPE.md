# Part 2: a small transformer, cooled through its position encoding (predictions written 26 December 2026, before training)

## Question
Can train-slow, test-normal tell apart, inside one set of weights, timing that is kept by a clock from timing that is set by content? Gemini proposed the design; this is its simplest form.

## Model and knob
Two-layer causal transformer, width 64, 4 heads, rotary position encoding (RoPE) on queries and keys, no other position signal. The only clock is the rotation: a key and a query Δ tokens apart differ by angles θ_i Δ. "Cooling during teaching" = train with every θ_i divided by s (rotation slower), test with the normal θ_i. A pattern learned at offset Δ' then appears at offset Δ'/s.

## One model, three tasks (three output channels; per-token fire/no-fire with a soft target)
- **Clock**: an anchor token c_k (k = 1..4) at a random place p. Fire at p + T_k, T = 6, 10, 14, 18. Only position can tell when.
- **Content**: a token a_k appears twice at random places. Fire at its second appearance. Position is irrelevant.
- **Mixed**: a token b_k appears twice. Fire K = 6 tokens after its second appearance. Content sets the start, the clock sets the rest.
Filler tokens elsewhere. Sequences of 56 tokens. Train at s = 1, 1.5, 2, two seeds each.

## Predictions (fire time = parabolic peak of the output channel, scored on fresh sequences at test speed)
1. Clock fires at T/s after the anchor (RMS error under 0.5 tokens for s > 1). Here the fixed part L should be 0: nothing else in the model counts.
2. Content fires at the second appearance, shift 0 (RMS under 0.5), at every s. Detection rate within 10 points of s = 1.
3. Mixed fires at K/s after the second appearance: the content part does not compress, the clock part does. This is the same law as before with the content-set part in the role of L.
If content shifts, or clock does not compress, the probe cannot separate the two in a transformer, and that is reported.
Expected weak point: tests ask for offsets that were never integer during training (position interpolation), so accuracy may fall at large s.
