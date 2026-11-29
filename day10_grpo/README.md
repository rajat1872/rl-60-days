# Day 10: GRPO, group-relative advantages and the k3 KL estimator

## The idea
PPO (Day 5) needs a **critic** V(s) to compute advantages. For LLMs that's a second network as big as the policy.
**GRPO** (Group Relative Policy Optimization, DeepSeekMath, Shao et al. 2024) drops the critic. For each prompt:

```
prompt ──► sample a GROUP of G answers from π_θ ──► score each one (verifier / reward model)
                                                        r = [r_1 … r_G]
                         advantage of answer i:   A_i = (r_i − mean(r)) / std(r)
                                                        │
             PPO-style clipped update on every token of answer i with A_i,  − β · KL(π_θ ‖ π_ref)
```

- **The group is the baseline.** "Better than your siblings" replaces "better than V(s)". No critic is needed.
- **If every answer gets the same reward** (all right or all wrong), every A_i = 0, and that prompt teaches **nothing**.
  That's why DAPO filters out such groups ("dynamic sampling"), and why prompt difficulty matters so much.
- **The KL is estimated with k3** (from John Schulman's note "Approximating KL Divergence"). With samples from π_θ
  and r = π_ref/π_θ:

      k1 = −log r                 unbiased, but negative on many samples, and very noisy
      k3 = (r − 1) − log r        unbiased, ≥ 0 on every sample, far lower variance when π_θ ≈ π_ref

- **Practical defaults have moved.** In TRL 1.x the `GRPOTrainer` defaults are `beta=0.0` (no KL term at all) and
  `loss_type="dapo"` (token-level loss normalisation). Many recent recipes found the KL leash unnecessary for verifiable
  rewards. Dr. GRPO (Liu et al. 2025) also argues the std division and per-answer length normalisation add bias.

## Run
    python day10_grpo/grpo_from_scratch.py
NumPy only; it takes under a second.

## Output (real run, seed 0)
```
== k1 vs k3 KL estimators (20,000 samples) ==
close to reference: true KL = 0.0069
  k1: mean 0.0061  std 0.1175  negative samples 45%
  k3: mean 0.0069  std 0.0066  negative samples 0%
far from reference: true KL = 0.5205
  k1: mean 0.5253  std 0.8398  negative samples 20%
  k3: mean 0.5192  std 0.8314  negative samples 0%

== GRPO on one prompt, group size 8, reward = 1 if the answer is correct ==
step  0 | group rewards [0 0 1 0 0 0 1 0] | P(correct) 0.167
step 10 | group rewards [1 0 0 1 0 1 0 1] | P(correct) 0.629
step 20 | group rewards [1 1 1 1 1 1 1 1] | P(correct) 0.931  <- all-same group: zero advantage, no learning signal
…
step 59 | group rewards [1 1 1 1 1 1 1 1] | P(correct) 0.984  <- all-same group: zero advantage, no learning signal
groups with zero learning signal: 35/60
final policy: [0.002 0.004 0.984 0.003 0.002 0.004]
```
- **Near the reference, k3 is about 18× less noisy than k1** (std 0.0066 vs 0.1175), and it's never negative, while
  45% of k1 samples are. That's the regime training lives in. Far from the reference the two are similar.
- **GRPO learns the verifiable answer from 0.167 to about 0.98 in roughly 20 steps.** After that, **35 of the 60
  groups were all-correct**, carrying zero signal. Only the KL term acts, and it slightly pulls P(correct) back
  (0.988 → 0.984). Wasted compute is the cost of easy prompts.

## Dry run: step 0
1. `policy = softmax(zeros) = 1/6` each, so P(correct) = 0.167. The group sampled 8 answers, and 2 were the correct
   one: `rewards = [0, 0, 1, 0, 0, 0, 1, 0]`.
2. `compute_group_relative_advantages` gives mean = 0.25 and std = √(0.25 · 0.75) = 0.433. So:
   - the correct answers get A = 0.75/0.433 = **+1.732**;
   - the wrong ones get A = −0.25/0.433 = **−0.577**.
3. Policy gradient on the logits = (1/8) Σ_i A_i · (onehot(a_i) − π). The advantages sum to 0, so the −π part
   cancels, leaving each answer with (1/8) × (the sum of advantages of the samples that picked it):
   - correct answer: 2 × 1.732 / 8 = **+0.433**;
   - each wrong sample takes 0.577/8 = 0.072 off its own answer's logit.
4. KL gradient at step 0 = 0, because the policy equals the reference. `logits += 0.5 × gradient`, so the correct
   logit rises by **+0.217**. By step 10, P(correct) is 0.63.

Hand checks asserted in the script:
- `[1, 0, 0, 1]` gives `[1, −1, −1, 1]`;
- an all-equal group gives all zeros;
- `k3` at ratio 2 is 2 − 1 − ln 2 = 0.3069.

## Read
- Shao et al. 2024, *DeepSeekMath* (arXiv:2402.03300), §4.1 (GRPO).
- J. Schulman, "Approximating KL Divergence" (joschu.net, 2020).
- Yu et al. 2025, *DAPO* (arXiv:2503.14476): dynamic sampling, token-level loss.

*Rebuilt Nov 27: the original Day 10 script was lost when the workspace was wiped. This is a fresh version of the
same lesson, run before publishing.*
