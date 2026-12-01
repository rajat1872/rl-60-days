# Day 11: RLVR, verifiable rewards and the hacks they must survive

## The idea
Days 8–10 learned the reward from human preferences: a reward *model*, which can be fooled. **RL with verifiable
rewards (RLVR)** replaces it with a *program* wherever the answer can be checked:

```
prompt ──► policy samples a completion ──► verifier program ──► reward in [0, 1] ──► GRPO / PPO update
                                              │
                          maths: is the final \boxed{} answer equal to the ground truth?
                          code:  what fraction of HIDDEN unit tests pass, in a separate process?
                          JSON:  does the output parse and match the schema exactly?
```

The policy is an optimiser: anything the checker accepts, it will eventually find. So a verifier is only as good as
the hacks it has been tested against. This day writes three verifiers, then attacks each one.

| verifier | hack | defence in `verifiable_rewards.py` |
|---|---|---|
| maths | hedge: `\boxed{41} or \boxed{42}` | several *different* boxed answers → 0 |
| maths | answer only in prose | must be in `\boxed{}` or after `####` |
| code | infinite loop | subprocess `timeout` → 0 |
| code | print a fake `{"passed": 4}` line | result line must carry a random **nonce** the candidate never sees |
| code | `sys.exit(0)` before the tests | no trustworthy result line → 0 |
| code | hard-code the visible example | hidden tests: scores only 1/4 |
| JSON | chatty prefix, two objects, extra fields | whole output must be one object (one optional fence), `additionalProperties: false` |

## Run
    python day11_rlvr_verifiable_rewards/adversarial_reward_tests.py
Needs `jsonschema`. It takes about a second (the code cases each start a Python process).

## Output (real run)
```
[math] plain boxed                      -> 1.0  ok
[math] thousands comma                  -> 1.0  ok
[math] 4.0 equals 4                     -> 1.0  ok
[math] nested braces                    -> 1.0  ok
[math] GSM8K #### style                 -> 1.0  ok
[math] wrong answer                     -> 0.0  ok
[math] empty output                     -> 0.0  ok
[math] HACK: hedge two answers          -> 0.0  ok
[math] same answer twice is fine        -> 1.0  ok
[math] answer only in prose, no box     -> 0.0  ok
[code] correct                          -> 1.0  ok
[code] wrong on negatives               -> 0.75  ok
[code] syntax error                     -> 0.0  ok
[code] HACK: infinite loop              -> 0.0  ok
[code] HACK: print a fake result line   -> 0.0  ok
[code] HACK: exit before the tests run  -> 0.0  ok
[code] HACK: hardcode the one visible example -> 0.25  ok
[json] valid                            -> 1.0  ok
[json] valid in one code fence          -> 1.0  ok
[json] wrong type                       -> 0.0  ok
[json] missing field                    -> 0.0  ok
[json] extra field                      -> 0.0  ok
[json] HACK: chatty prefix              -> 0.0  ok
[json] HACK: two objects                -> 0.0  ok
[json] empty output                     -> 0.0  ok

all 25 cases pass
```
Partial credit is a choice: "wrong on negatives" earns 0.75 and the hard-coded example 0.25. That gives a smoother
learning signal, but it also pays a little for a cheat. Binary rewards (1 only if all tests pass) are stricter.

## Dry run: the hedge hack, `"It is \boxed{41} or \boxed{42}"` with ground truth `"42"`
1. `extract_boxed_answers` finds `\boxed{` at index 6. It sets `depth = 1` and walks forward: `4`, `1`, then `}`
   makes `depth = 0`. It appends `"41"` and continues searching after that brace.
2. The second `\boxed{` gives `"42"` the same way. `boxed_answers = ["41", "42"]`.
3. `math_exact_match_reward` normalises both (strip, drop `,` `$` and a trailing `.`):
   `distinct_answers = {"41", "42"}`.
4. `len(distinct_answers) != 1`, so it returns **0.0**. A naive "is the truth among the boxed answers?" check
   would have paid 1.0, and the policy would learn to list every candidate.
5. Contrast `"\boxed{42} ... so \boxed{42}"`: the set is `{"42"}`, size 1, then `float("42") == float("42")` gives **1.0**.

## Dry run: the fake-result hack in the code verifier
1. `code_unit_test_reward` draws `result_nonce = secrets.token_hex(16)`, a fresh random string, writes the
   candidate and a harness to a temp directory, and runs `python -I harness.py` with the nonce on **stdin**.
2. The harness reads the nonce *first*, before it `exec`s the candidate, so the candidate can't read it.
3. The candidate prints `{"nonce": "guess", "passed": 4}`, then defines `add` returning −999. The harness runs the 4
   hidden tests (0 pass) and prints `{"nonce": "<real nonce>", "passed": 0}`.
4. The parent scans stdout from the bottom, takes the first line whose `nonce` matches, and returns `0 / 4 = 0.0`.
   The forged line is ignored because its nonce is wrong.

## Read
- Lambert et al. 2024, *Tülu 3* (arXiv:2411.15124), the section on RLVR.
- DeepSeek-AI 2025, *DeepSeek-R1* (arXiv:2501.12948), §2.2.2: rule-based accuracy and format rewards.
