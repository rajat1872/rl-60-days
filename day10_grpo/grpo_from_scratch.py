"""GRPO from scratch: group-relative advantages, the k3 KL estimator, and a tiny training run with a verifiable reward.

GRPO (DeepSeekMath, Shao et al. 2024) drops PPO's critic. For each prompt, sample a GROUP of G answers, score them,
and use each answer's reward relative to its own group as the advantage:  A_i = (r_i - mean(r)) / std(r).
"""
import numpy as np

NUMBER_OF_ANSWERS = 6          # one prompt, 6 possible answers; answer 2 is the correct one (verifiable reward)
CORRECT_ANSWER = 2
GROUP_SIZE = 8


def compute_group_relative_advantages(group_rewards, epsilon=1e-6):
    rewards = np.asarray(group_rewards, dtype=float)
    # Population std here for clean hand-checks; TRL uses torch.std (sample std). All-equal groups give 0 advantage.
    return (rewards - rewards.mean()) / (rewards.std() + epsilon)


def kl_k1(policy_logprob, reference_logprob):
    return policy_logprob - reference_logprob                     # unbiased, but can be negative per sample


def kl_k3(policy_logprob, reference_logprob):
    ratio = np.exp(reference_logprob - policy_logprob)            # pi_ref / pi_theta at a sample drawn from pi_theta
    return ratio - 1 - np.log(ratio)                              # unbiased AND >= 0 per sample (Schulman's k3)


def softmax(logits):
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def compare_kl_estimators(random_generator):
    reference = np.full(NUMBER_OF_ANSWERS, 1 / NUMBER_OF_ANSWERS)
    for label, policy in (("close to reference", np.array([0.20, 0.18, 0.17, 0.16, 0.15, 0.14])),
                          ("far from reference", np.array([0.50, 0.30, 0.10, 0.05, 0.03, 0.02]))):
        true_kl = float(np.sum(policy * np.log(policy / reference)))
        samples = random_generator.choice(NUMBER_OF_ANSWERS, size=20_000, p=policy)
        k1 = kl_k1(np.log(policy[samples]), np.log(reference[samples]))
        k3 = kl_k3(np.log(policy[samples]), np.log(reference[samples]))
        print(f"{label}: true KL = {true_kl:.4f}")
        print(f"  k1: mean {k1.mean():.4f}  std {k1.std():.4f}  negative samples {np.mean(k1 < 0):.0%}")
        print(f"  k3: mean {k3.mean():.4f}  std {k3.std():.4f}  negative samples {np.mean(k3 < 0):.0%}")


def train_grpo(random_generator, steps=60, learning_rate=0.5, beta=0.04):
    reference_logits = np.zeros(NUMBER_OF_ANSWERS)              # the "SFT model": uniform over answers
    logits = reference_logits.copy()
    dead_groups = 0
    for step in range(steps):
        policy = softmax(logits)
        group = random_generator.choice(NUMBER_OF_ANSWERS, size=GROUP_SIZE, p=policy)
        rewards = (group == CORRECT_ANSWER).astype(float)       # verifiable: exact match, no reward model
        advantages = compute_group_relative_advantages(rewards)
        # One on-policy update, so the PPO ratio is 1 and the clip is inactive; the gradient of
        # mean_i [ A_i * log pi(a_i) ] w.r.t. logits is mean_i A_i * (onehot(a_i) - pi)
        policy_gradient = np.zeros(NUMBER_OF_ANSWERS)
        for answer, advantage in zip(group, advantages):
            policy_gradient += advantage * (np.eye(NUMBER_OF_ANSWERS)[answer] - policy)
        policy_gradient /= GROUP_SIZE
        # Exact gradient of KL(pi || ref) w.r.t. logits (the k3 estimate's expectation): pi * (log(pi/ref) - KL)
        log_ratio = np.log(policy) - np.log(softmax(reference_logits))
        kl_gradient = policy * (log_ratio - np.sum(policy * log_ratio))
        logits += learning_rate * (policy_gradient - beta * kl_gradient)
        dead_group = rewards.min() == rewards.max()
        dead_groups += dead_group
        if step % 10 == 0 or step == steps - 1:
            print(f"step {step:2d} | group rewards {rewards.astype(int)} | P(correct) {policy[CORRECT_ANSWER]:.3f}"
                  f"{'  <- all-same group: zero advantage, no learning signal' if dead_group else ''}")
    print(f"groups with zero learning signal: {dead_groups}/{steps}")
    return softmax(logits)


def main():
    random_generator = np.random.default_rng(0)
    print("== k1 vs k3 KL estimators (20,000 samples) ==")
    compare_kl_estimators(random_generator)
    print("\n== GRPO on one prompt, group size 8, reward = 1 if the answer is correct ==")
    final_policy = train_grpo(random_generator)
    print("final policy:", final_policy.round(3))


if __name__ == "__main__":
    # Hand check: rewards [1, 0, 0, 1] -> mean 0.5, std 0.5 -> advantages [1, -1, -1, 1]
    assert np.allclose(compute_group_relative_advantages([1, 0, 0, 1]), [1, -1, -1, 1], atol=1e-5)
    # All-correct (or all-wrong) group -> every advantage is 0
    assert np.allclose(compute_group_relative_advantages([1, 1, 1, 1]), 0)
    # k3 at ratio 2: 2 - 1 - ln 2 = 0.3069 ; k3 is 0 exactly when policy == reference
    assert abs(kl_k3(np.log(0.25), np.log(0.5)) - 0.3069) < 1e-4 and kl_k3(-1.0, -1.0) == 0.0
    main()
