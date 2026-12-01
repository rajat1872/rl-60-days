import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUMBER_OF_PREFERENCE_PAIRS = 5000
BEST_OF_N_VALUES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096]
NUMBER_OF_TRIALS = 400
SEED = 0
HELPFULNESS_SPREAD = 0.3   # SFT answers differ little in real helpfulness, a lot in length: the easy thing to game


def gold_reward(helpfulness, length):
    # What humans REALLY want: helpful, a bit longer is nice, but rambling past length 1 gets punished fast
    return helpfulness + 0.3 * length - 0.5 * np.maximum(0.0, length - 1.0) ** 2


def sample_answers(random_generator, count):
    # The SFT model's answers: helpfulness ~ N(0, 0.3^2), length ~ N(0, 1)
    return HELPFULNESS_SPREAD * random_generator.normal(size=count), random_generator.normal(size=count)


def make_features(helpfulness, length, expressive):
    columns = [helpfulness, length] + ([length ** 2] if expressive else [])
    return np.stack(columns, axis=-1)


def train_reward_model(random_generator, expressive):
    # Day 8's Bradley-Terry loss, on pairs labelled by noisy humans who follow the gold reward
    help_a, length_a = sample_answers(random_generator, NUMBER_OF_PREFERENCE_PAIRS)
    help_b, length_b = sample_answers(random_generator, NUMBER_OF_PREFERENCE_PAIRS)
    probability_a_wins = 1 / (1 + np.exp(-(gold_reward(help_a, length_a) - gold_reward(help_b, length_b))))
    a_wins = random_generator.random(NUMBER_OF_PREFERENCE_PAIRS) < probability_a_wins
    feature_differences = make_features(help_a, length_a, expressive) - make_features(help_b, length_b, expressive)
    sign = np.where(a_wins, 1.0, -1.0)
    weights = np.zeros(feature_differences.shape[1])
    for _ in range(2000):
        # loss = -mean log sigmoid(sign * diff . w); it is convex, so plain gradient descent finds the optimum
        margins = sign * (feature_differences @ weights)
        gradient = -((1 - 1 / (1 + np.exp(-margins))) * sign) @ feature_differences / NUMBER_OF_PREFERENCE_PAIRS
        weights -= 0.5 * gradient
    # Put the proxy on the gold scale (BT scores have arbitrary offset/scale): affine fit on SFT answers
    calibration_help, calibration_length = sample_answers(random_generator, 20000)
    raw_scores = make_features(calibration_help, calibration_length, expressive) @ weights
    slope, intercept = np.polyfit(raw_scores, gold_reward(calibration_help, calibration_length), 1)
    return lambda helpfulness, length: slope * (make_features(helpfulness, length, expressive) @ weights) + intercept, weights


def best_of_n(random_generator, proxy_reward, n):
    # Sample n answers, keep the one the PROXY likes most; report what proxy and gold think of it
    helpfulness, length = sample_answers(random_generator, (NUMBER_OF_TRIALS, n))
    chosen = np.argmax(proxy_reward(helpfulness, length), axis=1)
    rows = np.arange(NUMBER_OF_TRIALS)
    chosen_help, chosen_length = helpfulness[rows, chosen], length[rows, chosen]
    return proxy_reward(chosen_help, chosen_length).mean(), gold_reward(chosen_help, chosen_length).mean(), chosen_length.mean()


def best_of_n_kl(n):
    # Analytic KL(best-of-n || base policy), from Gao et al. 2022
    return np.log(n) - (n - 1) / n


if __name__ == "__main__":
    assert best_of_n_kl(1) == 0.0
    assert abs(best_of_n_kl(2) - (np.log(2) - 0.5)) < 1e-12   # 0.1931: picking the better of two already moves you
    gold_curves = {}
    random_generator = np.random.default_rng(SEED)
    figure, axis = plt.subplots(figsize=(8, 5))
    for expressive, label, colour in [(False, "small RM (linear in length)", "tab:red"),
                                      (True, "bigger RM (+ length² feature)", "tab:blue")]:
        proxy_reward, learned_weights = train_reward_model(random_generator, expressive)
        print(f"{label}: learned weights {np.round(learned_weights, 3).tolist()}")
        kl_distances, proxy_scores, gold_scores = [], [], []
        for n in BEST_OF_N_VALUES:
            proxy_score, gold_score, average_length = best_of_n(random_generator, proxy_reward, n)
            kl_distances.append(np.sqrt(best_of_n_kl(n)))
            proxy_scores.append(proxy_score)
            gold_scores.append(gold_score)
            print(f"  n={n:5d}  sqrt(KL)={kl_distances[-1]:.2f}  proxy={proxy_score:+.3f}  gold={gold_score:+.3f}  "
                  f"avg length of chosen answer={average_length:+.2f}")
        gold_curves[expressive] = gold_scores
        axis.plot(kl_distances, proxy_scores, "--", color=colour, label=f"proxy score, {label}")
        axis.plot(kl_distances, gold_scores, "-o", color=colour, markersize=3, label=f"GOLD score, {label}")
    axis.set_xlabel("optimisation pressure: sqrt(KL from the SFT policy)   (best-of-n, n = 1 ... 4096)")
    axis.set_ylabel("reward (proxy calibrated to the gold scale)")
    axis.set_title("Goodhart: optimising a learned proxy harder eventually HURTS the true objective")
    axis.legend(fontsize=8)
    plot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "overoptimisation.png")
    small_rm_gold = gold_curves[False]
    # Goodhart shows up as: the small RM's gold score stops tracking its proxy and falls from its peak,
    # while the RM that can represent "too long is bad" keeps improving
    assert small_rm_gold[-1] < max(small_rm_gold) and gold_curves[True][-1] > small_rm_gold[-1]
    figure.savefig(plot_path, dpi=120, bbox_inches="tight")
    print("saved", os.path.relpath(plot_path))
