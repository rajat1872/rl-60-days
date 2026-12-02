# Offline smoke test: runs day13's run_grpo end to end on CPU with a tiny random Qwen2 model and a toy dataset.
# Proves the training loop, reward wiring and logging work. It does NOT show real learning (no HF Hub, no GPU here).
import tempfile

import torch
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from grpo_gsm8k import correctness_reward, format_reward, make_grpo_config, print_training_curve, run_grpo

VOCABULARY_WORDS = ["what", "is", "two", "plus", "<think>", "</think>", "add", "them", "\\boxed{4}", "\\boxed{5}", "maybe"]
NUMBER_OF_GENERATIONS = 4
recorded_reward_batches = []


def build_tiny_tokenizer():
    vocabulary = {word: index for index, word in enumerate(["<pad>", "<eos>", "<unk>"] + VOCABULARY_WORDS)}
    word_level = Tokenizer(models.WordLevel(vocab=vocabulary, unk_token="<unk>"))
    word_level.pre_tokenizer = pre_tokenizers.WhitespaceSplit()   # keep "\boxed{4}" as ONE token
    return PreTrainedTokenizerFast(tokenizer_object=word_level, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def recording_correctness_reward(completions, ground_truth, **kwargs):
    rewards = correctness_reward(completions, ground_truth)
    recorded_reward_batches.append((list(completions), rewards))
    return rewards


recording_correctness_reward.__name__ = "correctness_reward"  # TRL logs each reward under its function's name

if __name__ == "__main__":
    assert correctness_reward([[{"role": "assistant", "content": "<think>x</think> \\boxed{1,234}"}]], ["1234"]) == [1.0]
    assert format_reward(["<think> add them </think> \\boxed{4}", "\\boxed{4}"]) == [1.0, 0.0]

    torch.manual_seed(0)
    tokenizer = build_tiny_tokenizer()
    tiny_model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id))
    toy_dataset = Dataset.from_dict({"prompt": ["what is two plus two"] * 16, "ground_truth": ["4"] * 16})

    config = make_grpo_config(tempfile.mkdtemp(prefix="grpo-smoke-"), max_steps=3, use_cpu=True, num_generations=NUMBER_OF_GENERATIONS,
                              max_completion_length=6, per_device_train_batch_size=4, learning_rate=1e-3)
    config.logging_steps = 1
    trainer = run_grpo(tiny_model, tokenizer, toy_dataset, config,
                       reward_functions=(recording_correctness_reward, format_reward))
    print_training_curve(trainer)

    completions, rewards = recorded_reward_batches[0]
    print("\nfirst generation batch (one group of", NUMBER_OF_GENERATIONS, "answers to the same prompt):")
    for completion, reward in zip(completions[:NUMBER_OF_GENERATIONS], rewards[:NUMBER_OF_GENERATIONS]):
        print(f"  reward {reward}  <-  {completion!r}")
    first_group_rewards = torch.tensor(rewards[:NUMBER_OF_GENERATIONS])
    # Day 10's formula with TRL's choices: sample std (n-1) and +1e-4 so an all-equal group gives 0, not NaN
    advantages = (first_group_rewards - first_group_rewards.mean()) / (first_group_rewards.std() + 1e-4)
    print("advantages for that group (correctness only, as Day 10):", [round(value, 4) for value in advantages.tolist()])
    print("smoke test: GRPO training loop ran end to end")
