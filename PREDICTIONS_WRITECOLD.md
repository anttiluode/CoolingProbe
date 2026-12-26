# Part 4: write cold, read warm, inside one forward pass (predictions written 26 December 2026, before running)

## What is already known (literature check, same day)
Barbero et al. 2024 ("Round and Round We Go!", arXiv 2410.06205) showed in Gemma 7B that positional attention heads are built from the fastest rotary frequencies and that the slowest frequencies seem to carry meaning; later work (arXiv 2511.11579, 2605.31558) reports the same split between positional and symbolic heads. Part 3's finding (previous-token heads read only the fast pairs) is therefore a replication. I found no work that writes part of a context on a slowed clock and reads it on a normal one, or that measures a fixed per-head latency this way. The suggestion to do it within one forward pass came from a second Claude session working on the same disk.

## The manipulation
A context of N tokens is "written cold": token n gets position n/s. The continuation is "read warm": token j (j = 0, 1, ...) gets position (N - 1)/s + 1 + j, so time continues from the end of the compressed past at the normal spacing. No weights change; only position ids (fractional positions are accepted by the rotary code; checked).

For a head that attends by time offset k, a query at continuation token j reaches k back in time: j + 1 steps of that are warm (normal spacing), the rest is cold. In token count it lands at (j + 1) + s(k - j - 1) tokens back. That is the mixed law (T - L)/s + L run backwards, with the warm-written part j + 1 playing L. A head that attends by content (for example an induction head finding the token after an earlier copy) lands on the same token whatever s is.

## Inputs
Prefix = random segment A (32 tokens) + random filler B (32 tokens), N = 64. Continuation = the first 8 tokens of A again. So an induction head at continuation token j should attend to A's token j + 1. s in {0.67, 0.8, 1, 1.25, 1.5}; 16 random sequences.

## Per-head measurement
For each head and each continuation query j, attention restricted to prefix keys 1..N-1 (the first token is left out because many heads park attention there) and renormalised; M(s) = mean token offset back from the query, averaged over queries and sequences. Fit M(s) = a + b*s. The "clock fraction" f = b / (M(1) - (j+1)) is 1 for a head that reads pure time and 0 for one that reads pure content. Heads are typed at s = 1 only:
- induction heads: over 30% of prefix attention on the induction target;
- local heads: not induction, over half of prefix attention within the last 8 prefix tokens.

## Predictions
1. Induction heads: |f| < 0.2 (they read content).
2. Local heads: f between 0.7 and 1.3 (they read time, with the warm steps as L).
3. Across all heads with at least 20% of their attention on the prefix, most (over 60%) have f within 0.25 of 0 or of 1: heads read time or content, few mix.
4. The same three hold in Qwen3-1.7B, SmolLM2-1.7B (Llama-style rotary) and Pythia-1B (rotary on a quarter of each head's dimensions).
5. Behaviour: top-1 accuracy at continuing A within 15 points of s = 1 at s = 0.8 and 1.25.
Failures are reported as failures.
