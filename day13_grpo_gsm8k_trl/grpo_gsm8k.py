# GRPO on GSM8K with TRL, rewarded by the Day 11 exact-match verifier.
# Colab: Runtime > Change runtime type > GPU, upload this folder and day11_rlvr_verifiable_rewards/, then:
#   pip install trl datasets jsonschema
import os
import re
import sys

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "day11_rlvr_verifiable_rewards"))
from verifiable_rewards import math_exact_match_reward  # noqa: E402  (the Day 11 verifier)

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
NUMBER_OF_TRAINING_QUESTIONS = 2000
SYSTEM_PROMPT = ("Solve the problem. Think step by step inside <think> </think>, "
                 "then give only the final number as \\boxed{answer}.")


def extract_ground_truth(gsm8k_answer_text):
    return gsm8k_answer_text.split("####")[-1].strip().replace(",", "")   # "...#### 1,234" -> "1234"


def build_prompt_dataset(split, count):
    questions = load_dataset("openai/gsm8k", "main", split=split).select(range(count))
    return questions.map(lambda row: {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": row["question"]}],
        "ground_truth": extract_ground_truth(row["answer"]),
    }, remove_columns=questions.column_names)


def completion_text(completion):
    # Conversational datasets give [{"role": "assistant", "content": ...}]; plain-text datasets give a string
    return completion[0]["content"] if isinstance(completion, list) else completion


def correctness_reward(completions, ground_truth, **kwargs):
    # TRL passes every extra dataset column (here: ground_truth) as a keyword argument, one value per completion
    return [math_exact_match_reward(completion_text(completion), truth)
            for completion, truth in zip(completions, ground_truth)]


def format_reward(completions, **kwargs):
    pattern = re.compile(r"^\s*<think>.+?</think>.*\\boxed\{.+\}", flags=re.DOTALL)
    return [1.0 if pattern.match(completion_text(completion)) else 0.0 for completion in completions]


def make_grpo_config(output_directory, max_steps, use_cpu=False, num_generations=8,
                     max_completion_length=256, per_device_train_batch_size=8, learning_rate=5e-6):
    bf16_available = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return GRPOConfig(
        output_dir=output_directory,
        num_generations=num_generations,                   # G answers per question
        max_completion_length=max_completion_length,       # GSM8K reasoning fits in ~256 tokens
        temperature=1.0,                                   # siblings must differ, or std = 0 and nothing is learned
        beta=0.0,                                          # TRL default: no KL, no reference model (saves memory)
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=4,                     # 4 x 8 = 32 completions = 4 questions x 8 answers
        learning_rate=learning_rate,
        reward_weights=[1.0, 0.2],                         # correctness matters 5x more than format
        max_steps=max_steps,
        logging_steps=5,
        bf16=bf16_available,
        gradient_checkpointing=not use_cpu,
        use_cpu=use_cpu,
        report_to="none",
    )


def run_grpo(model, tokenizer, train_dataset, config, reward_functions=(correctness_reward, format_reward)):
    trainer = GRPOTrainer(model=model, reward_funcs=list(reward_functions), args=config,
                          train_dataset=train_dataset, processing_class=tokenizer)
    trainer.train()
    return trainer


def print_training_curve(trainer):
    for log_entry in trainer.state.log_history:
        if "reward" in log_entry:
            print(f"step {log_entry['step']:4d} | reward {log_entry['reward']:.3f} ± {log_entry.get('reward_std', 0):.3f} | "
                  f"correct {log_entry.get('rewards/correctness_reward/mean', float('nan')):.3f} | "
                  f"format {log_entry.get('rewards/format_reward/mean', float('nan')):.3f} | "
                  f"zero-std groups {log_entry.get('frac_reward_zero_std', float('nan')):.2f} | "
                  f"length {log_entry.get('completions/mean_length', float('nan')):.0f}")


if __name__ == "__main__":
    bf16_available = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16 if bf16_available else torch.float32)
    trainer = run_grpo(model, tokenizer, build_prompt_dataset("train", NUMBER_OF_TRAINING_QUESTIONS),
                       make_grpo_config("qwen2.5-0.5b-grpo-gsm8k", max_steps=150))
    print_training_curve(trainer)
