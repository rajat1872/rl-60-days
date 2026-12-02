# Day 13: GRPO on GSM8K with TRL, rewarded by the Day 11 verifier

## The idea
Day 10 wrote GRPO by hand on a 6-answer toy. Day 11 wrote a verifier that can't be hedged. Today puts them together
the way real RLVR runs do: a real model, a real dataset, and TRL's `GRPOTrainer`.

```
GSM8K question ──► Qwen2.5-0.5B-Instruct samples G = 8 answers (temperature 1.0)
                        │
                        ├─► correctness_reward: Day 11 math_exact_match_reward(\boxed{…} vs "#### answer")  weight 1.0
                        └─► format_reward:      "<think> … </think> … \boxed{…}"                             weight 0.2
                        │
               reward_i = 1.0·correct_i + 0.2·format_i
               A_i = (reward_i − mean(group)) / (std(group) + 1e-4)      ← Day 10
                        │
               clipped policy-gradient update on every token of answer i   (beta = 0: no KL, no reference model)
```

Choices in `make_grpo_config` and why:
- `temperature=1.0`: the G siblings must differ. If they're identical, std = 0 and the group teaches nothing.
- `beta=0.0`: TRL's default. No reference model, which saves a full copy of the weights.
- `reward_weights=[1.0, 0.2]`: format is a hint, not the goal. A perfectly formatted wrong answer earns only 0.2.
- 4 × 8 accumulation: each optimiser step sees 32 completions = 4 questions × 8 answers.

## Files
| file | what it does | runs here? |
|---|---|---|
| `grpo_gsm8k.py` | the real run: GSM8K train split (2,000 questions), Qwen2.5-0.5B-Instruct, 150 steps | ❌ needs the Hugging Face Hub (model + dataset) and a GPU |
| `grpo_smoke_test_cpu.py` | the same `run_grpo`, the same reward functions and config builder, on a tiny random 2-layer Qwen2 with an 11-word vocabulary, 3 steps on CPU | ✅ |

## Run
    python day13_grpo_gsm8k_trl/grpo_smoke_test_cpu.py      # CPU, ~10 s, fully offline
    python day13_grpo_gsm8k_trl/grpo_gsm8k.py               # GPU + Hugging Face Hub (e.g. Colab)
Needs `torch`, `transformers`, `trl`, `datasets`, `tokenizers` and `jsonschema` (see `requirements.txt`).

## Output (real run of the smoke test)
```
step    1 | reward 0.188 ± 0.403 | correct 0.188 | format 0.000 | zero-std groups 0.50 | length 5
step    2 | reward 0.188 ± 0.403 | correct 0.188 | format 0.000 | zero-std groups 0.25 | length 4
step    3 | reward 0.125 ± 0.342 | correct 0.125 | format 0.000 | zero-std groups 0.50 | length 4

first generation batch (one group of 4 answers to the same prompt):
  reward 1.0  <-  '\\boxed{4} </think> them is'
  reward 1.0  <-  'add \\boxed{4} them \\boxed{4}'
  reward 0.0  <-  '</think> plus what </think>'
  reward 0.0  <-  'is is them what two'
advantages for that group (correctness only, as Day 10): [0.8659, 0.8659, -0.8659, -0.8659]
smoke test: GRPO training loop ran end to end
```
What this proves, and what it doesn't:
- **Proves:** the trainer, the reward wiring (TRL passes the `ground_truth` column into the reward function), the
  logging, and the advantage maths all work end to end.
- **Doesn't prove learning.** A random 2-layer model in 3 steps only babbles. The reward moving from 0.188 to 0.125 is
  noise.
- **Zero-std groups 0.25–0.50:** a quarter to half of all groups were all-wrong, so they carried no gradient. That's
  Day 10's "dead groups" in a real trainer's logs. On GSM8K you'd watch this metric to see whether questions are
  too hard or too easy.
- `'add \boxed{4} them \boxed{4}'` earns 1.0: the same answer boxed twice is allowed. The Day 11 hedge rule only
  rejects *different* boxed answers.
- Format reward is 0 for every answer: babble never produces `<think> … </think>` in the right order.

The full GSM8K run was **not executed here**. This workspace has no Hugging Face Hub access and no GPU, so there is
no output from it in this README.

## Dry run: the advantages printed above
1. The first group is 4 answers to "what is two plus two". `correctness_reward` calls `math_exact_match_reward` on
   each one:
   - answers 1 and 2 contain `\boxed{4}` (once, and twice with the same value), so their rewards are `[1.0, 1.0]`;
   - answers 3 and 4 have no `\boxed{}` and no `####`, so their rewards are `[0.0, 0.0]`.
2. `first_group_rewards = [1, 1, 0, 0]`, so the mean is 0.5.
3. Sample std (n − 1, as TRL does) = √((0.25 · 4) / 3) = √(1/3) = 0.5774.
4. A = (1 − 0.5) / (0.5774 + 0.0001) = **+0.8659** for the right answers and **−0.8659** for the wrong ones. Day 10
   used the population std (÷ n = 0.5), which would give ±1.0. The ranking is the same; only the scale differs.
5. The trainer multiplies each token's log-prob ratio by its answer's A, so every token of `\boxed{4} …` is pushed
   up and every token of the babble is pushed down.

## Read
- Shao et al. 2024, *DeepSeekMath* (arXiv:2402.03300): GRPO.
- Cobbe et al. 2021, *Training Verifiers to Solve Math Word Problems* (arXiv:2110.14168): the GSM8K dataset.
- TRL documentation, `GRPOTrainer` (huggingface.co/docs/trl).

*Changes from the original scripts, so they run inside this repo:*
- *`grpo_gsm8k.py` imports the Day 11 verifier from `day11_rlvr_verifiable_rewards/`.*
- *The smoke test computes the advantages inline instead of importing an older Day 10 helper.*
- *It writes to a temporary directory.*
- *It logs the recording wrapper under the name `correctness_reward`.*
- *It was run with TRL 1.19.*
