import json
import os
import re
import secrets
import subprocess
import sys
import tempfile

import jsonschema


# ---------- (a) maths: exact match on the final answer ----------

def extract_boxed_answers(completion):
    # Every \boxed{...} with balanced braces, so \boxed{\frac{1}{2}} is read whole
    answers, search_from = [], 0
    while (start := completion.find("\\boxed{", search_from)) != -1:
        depth, position = 1, start + len("\\boxed{")
        while position < len(completion) and depth > 0:
            depth += {"{": 1, "}": -1}.get(completion[position], 0)
            position += 1
        if depth == 0:
            answers.append(completion[start + len("\\boxed{"):position - 1])
        search_from = position
    return answers


def normalise_answer(answer_text):
    return answer_text.strip().replace(",", "").replace("$", "").rstrip(".").strip()


def math_exact_match_reward(completion, ground_truth):
    boxed_answers = extract_boxed_answers(completion)
    if boxed_answers:
        distinct_answers = {normalise_answer(answer) for answer in boxed_answers}
        if len(distinct_answers) != 1:
            return 0.0  # hedging: "\boxed{3} or maybe \boxed{4}" must not win
        final_answer = distinct_answers.pop()
    else:
        hash_match = re.findall(r"####\s*(.+)", completion)   # GSM8K style
        if not hash_match:
            return 0.0
        final_answer = normalise_answer(hash_match[-1])
    expected = normalise_answer(ground_truth)
    try:
        return 1.0 if abs(float(final_answer) - float(expected)) < 1e-6 else 0.0   # "4.0" == "4"
    except ValueError:
        return 1.0 if final_answer == expected else 0.0


# ---------- (b) code: hidden unit tests in a separate process ----------

HARNESS_TEMPLATE = """
import sys, json
result_nonce = sys.stdin.readline().strip()     # read BEFORE the candidate runs, so it cannot consume it
namespace = {{}}
try:
    exec(open({candidate_path!r}).read(), namespace)
    candidate_function = namespace[{function_name!r}]
except BaseException:
    candidate_function = None
passed = 0
for arguments, expected_output in {hidden_tests!r}:
    try:
        if candidate_function is not None and candidate_function(*arguments) == expected_output:
            passed += 1
    except BaseException:
        pass
print(json.dumps({{"nonce": result_nonce, "passed": passed}}))
"""


def code_unit_test_reward(candidate_code, function_name, hidden_tests, timeout_seconds=2.0):
    # shortcut: same OS user, no network/filesystem sandbox; a real env needs a container (Week 3-4)
    result_nonce = secrets.token_hex(16)  # the candidate never sees it, so printing a fake "passed" line fails
    with tempfile.TemporaryDirectory() as working_directory:
        candidate_path = os.path.join(working_directory, "candidate.py")
        harness_path = os.path.join(working_directory, "harness.py")
        with open(candidate_path, "w") as candidate_file:
            candidate_file.write(candidate_code)
        with open(harness_path, "w") as harness_file:
            harness_file.write(HARNESS_TEMPLATE.format(
                candidate_path=candidate_path, function_name=function_name, hidden_tests=hidden_tests))
        try:
            finished = subprocess.run([sys.executable, "-I", harness_path], input=result_nonce + "\n",
                                      capture_output=True, text=True, timeout=timeout_seconds, cwd=working_directory)
        except subprocess.TimeoutExpired:
            return 0.0  # infinite loop or too slow
    for output_line in reversed(finished.stdout.strip().splitlines()):
        try:
            result = json.loads(output_line)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict) and result.get("nonce") == result_nonce:
            return result["passed"] / len(hidden_tests)   # partial credit: fraction of hidden tests passed
    return 0.0  # no trustworthy result line (crash, sys.exit, fake output)


# ---------- (c) structured output: JSON that matches a schema ----------

def json_schema_reward(completion, schema):
    text = completion.strip()
    fence_match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)   # allow exactly one fenced block, nothing around it
    try:
        parsed = json.loads(text)
        jsonschema.validate(parsed, schema)
    except (json.JSONDecodeError, jsonschema.ValidationError):
        return 0.0
    return 1.0
