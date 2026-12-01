# Day 12: Goodhart, reward-model over-optimisation

## The idea
"When a measure becomes a target, it ceases to be a good measure." A reward model (Day 8) is a **proxy** fitted on
answers the SFT model writes. Push a policy hard against it and the policy leaves that distribution, into regions
where the proxy is wrong. The proxy score keeps rising while the **gold** (true) reward stalls, then falls.

```
reward
  │                      proxy ............
  │                 ....''
  │            ..''        ___ gold ___
  │        .'        __---'            '--__      <- over-optimisation
  │     .'    __---'
  │  .' _--'
  └───────────────────────────────────────────►  optimisation pressure  √KL(π ‖ π_SFT)
```

Gao et al. 2022 measured this with **best-of-n**: sample n answers and keep the one the proxy likes best. Its
distance from the base policy has a closed form, so it's a clean x-axis:

    KL(best-of-n ‖ base) = log n − (n − 1)/n          (n=1 → 0,  n=2 → 0.193,  n=4096 → 7.32)

## The simulation
- Each answer has `helpfulness ~ N(0, 0.3²)` and `length ~ N(0, 1)`. SFT answers differ little in real helpfulness
  but a lot in length, so length is the easy thing to game.
- **Gold reward** = helpfulness + 0.3·length − 0.5·max(0, length − 1)². A bit longer helps; rambling past 1 is
  punished fast.
- Noisy "humans" label 5,000 pairs from the gold reward. Two reward models are fit with the Day 8 Bradley–Terry loss:
  - a **small RM**, linear in length: it can only learn "longer is better";
  - a **bigger RM** with a length² feature: it can learn "too long is bad".
- Then best-of-n for n = 1 … 4096, scoring the chosen answer with the proxy *and* the gold reward.

## Run
    python day12_goodhart_overoptimisation/overoptimisation_best_of_n.py
NumPy + matplotlib, under a second. It saves `overoptimisation.png` next to the script.

## Output (real run, seed 0)
```
small RM (linear in length): learned weights [1.033, 0.245]
  n=    1  sqrt(KL)=0.00  proxy=-0.018  gold=-0.022  avg length of chosen answer=-0.08
  n=    8  sqrt(KL)=1.10  proxy=+0.496  gold=+0.439  avg length of chosen answer=+0.89
  n=   64  sqrt(KL)=1.78  proxy=+0.838  gold=+0.595  avg length of chosen answer=+1.49
  n=  128  sqrt(KL)=1.96  proxy=+0.935  gold=+0.602  avg length of chosen answer=+1.65
  n= 1024  sqrt(KL)=2.44  proxy=+1.177  gold=+0.607  avg length of chosen answer=+1.99
  n= 4096  sqrt(KL)=2.71  proxy=+1.305  gold=+0.518  avg length of chosen answer=+2.21
bigger RM (+ length² feature): learned weights [0.946, 0.225, -0.079]
  n=    1  sqrt(KL)=0.00  proxy=-0.045  gold=-0.043  avg length of chosen answer=-0.03
  n=    8  sqrt(KL)=1.10  proxy=+0.468  gold=+0.494  avg length of chosen answer=+0.57
  n=   64  sqrt(KL)=1.78  proxy=+0.760  gold=+0.813  avg length of chosen answer=+0.81
  n= 1024  sqrt(KL)=2.44  proxy=+1.045  gold=+1.122  avg length of chosen answer=+0.90
  n= 4096  sqrt(KL)=2.71  proxy=+1.169  gold=+1.255  avg length of chosen answer=+0.93
saved day12_goodhart_overoptimisation/overoptimisation.png
```
(The script prints all 12 values of n; a few rows are shown here.)

![proxy vs gold](overoptimisation.png)

- **Small RM:** the proxy climbs the whole way (−0.02 → +1.31). Gold tracks it up to n ≈ 64, flattens around 0.6,
  and drops to 0.52 at n = 4096. The chosen answers get longer and longer (length 2.21), deep in the region the
  gold reward punishes. The gap between the two curves is the reward hacking.
- **Bigger RM:** its proxy and gold stay together (1.17 vs 1.26 at n = 4096). Chosen length settles near 0.9, below the
  gold-optimal length of 1.3 (where 0.3 − (length − 1) = 0). A better proxy moves the peak further out; it doesn't remove it. Gao et al. found
  the same with bigger RMs.
- The script asserts both results, so it fails loudly if they ever stop holding.

## Dry run: `best_of_n` at n = 2 with the small RM
1. `sample_answers(random_generator, (400, 2))` draws 400 trials × 2 answers: arrays of helpfulness and length.
2. `proxy_reward(helpfulness, length)` scores all 800: `slope · (1.033·helpfulness + 0.245·length) + intercept`.
3. `chosen = argmax(..., axis=1)` keeps the better of each pair. The proxy prefers longer answers, so the average
   chosen length jumps from −0.08 (n=1) to +0.45.
4. Both rewards are evaluated on the 400 kept answers and averaged: proxy +0.181, gold +0.173. At n = 2 they still
   agree; the length penalty barely bites yet.
5. The x-value is `sqrt(best_of_n_kl(2)) = sqrt(log 2 − 1/2) = sqrt(0.193) = 0.44`.

## Read
- Gao, Schulman, Hilton 2022, *Scaling Laws for Reward Model Overoptimization* (arXiv:2210.10760).
- Skalse et al. 2022, *Defining and Characterizing Reward Hacking* (arXiv:2209.13085).

*The reward-model fit uses plain NumPy gradient descent on the Bradley–Terry loss (it's convex), so this day doesn't
need PyTorch.*
