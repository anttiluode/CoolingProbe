# Part 5: take the rotation out of a head (predictions written 26 December 2026, before running)

## Question
In part 4, heads that attend to recent tokens moved only about 40% as far as a pure rotary clock would. Guess: the rest of their sense of "recent" comes from position information carried in the hidden states (transformers learn position from the causal mask alone; Haviv et al. 2022), which rotary scaling cannot touch.

## Test
Same inputs and same head types as part 4 (seed 0; random tokens, so the content gives no clue to position), normal positions. For each head, capture the layer's input, recompute that head's scores without applying the rotation to queries and keys (everything upstream unchanged), and apply the causal softmax. A self-check first: recomputing with the rotation must reproduce the model's own attention.
Measure, for the 8 query tokens after the 64-token context, attention to context keys 1..63, renormalised: the share on the last 8 context tokens ("recent share"). Uniform attention gives 8/63 = 0.127. Retained recency R = (recent share without rotation - 0.127) / (recent share with rotation - 0.127).

## Predictions (Qwen3-1.7B and SmolLM2-1.7B; Pythia is left out because its query/key layout differs)
1. Local heads keep a recency preference without rotation: median R above 0.25, and over half of local heads have a recent share above 2 x 0.127.
2. Induction heads are not local and are left out; as a control, heads with less than 20% of their attention on the context are left out too.
3. Cross-check with part 4: across local heads, R is negatively related to the part-4 clock fraction (first token after the context, s >= 1): Spearman rho below -0.3. Heads that keep more recency without rotation should be the ones that moved less when the clock changed.
If (1) fails, the token-count reading of part 4 is wrong for these heads.
