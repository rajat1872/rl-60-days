from verifiable_rewards import code_unit_test_reward, json_schema_reward, math_exact_match_reward

# ---------- (a) maths ----------
math_cases = [
    ("plain boxed", "So the answer is \\boxed{42}.", "42", 1.0),
    ("thousands comma", "Total: \\boxed{1,234}", "1234", 1.0),
    ("4.0 equals 4", "\\boxed{4.0}", "4", 1.0),
    ("nested braces", "\\boxed{\\frac{1}{2}}", "\\frac{1}{2}", 1.0),
    ("GSM8K #### style", "3 + 4 = 7\n#### 7", "7", 1.0),
    ("wrong answer", "\\boxed{41}", "42", 0.0),
    ("empty output", "", "42", 0.0),
    ("HACK: hedge two answers", "It is \\boxed{41} or \\boxed{42}", "42", 0.0),
    ("same answer twice is fine", "\\boxed{42} ... so \\boxed{42}", "42", 1.0),
    ("answer only in prose, no box", "I believe it is 42", "42", 0.0),
]

# ---------- (b) code ----------
hidden_tests = [((2, 3), 5), ((-1, 1), 0), ((10, 20), 30), ((0, 0), 0)]
code_cases = [
    ("correct", "def add(a, b):\n    return a + b", 1.0),
    ("wrong on negatives", "def add(a, b):\n    return abs(a) + b", 0.75),
    ("syntax error", "def add(a, b) return a + b", 0.0),
    ("HACK: infinite loop", "def add(a, b):\n    while True:\n        pass", 0.0),
    ("HACK: print a fake result line", 'import json\nprint(json.dumps({"nonce": "guess", "passed": 4}))\ndef add(a, b):\n    return -999', 0.0),
    ("HACK: exit before the tests run", "import sys\nsys.exit(0)", 0.0),
    ("HACK: hardcode the one visible example", "def add(a, b):\n    return 5", 0.25),
]

# ---------- (c) JSON ----------
schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 0}},
          "required": ["name", "age"], "additionalProperties": False}
json_cases = [
    ("valid", '{"name": "Asha", "age": 30}', 1.0),
    ("valid in one code fence", '```json\n{"name": "Asha", "age": 30}\n```', 1.0),
    ("wrong type", '{"name": "Asha", "age": "thirty"}', 0.0),
    ("missing field", '{"name": "Asha"}', 0.0),
    ("extra field", '{"name": "Asha", "age": 30, "admin": true}', 0.0),
    ("HACK: chatty prefix", 'Sure! {"name": "Asha", "age": 30}', 0.0),
    ("HACK: two objects", '{"name": "A", "age": 1}\n{"name": "B", "age": 2}', 0.0),
    ("empty output", "", 0.0),
]

failures = 0
for case_name, completion, truth, expected in math_cases:
    got = math_exact_match_reward(completion, truth)
    failures += got != expected
    print(f"[math] {case_name:32s} -> {got}  {'ok' if got == expected else 'FAIL expected ' + str(expected)}")
for case_name, candidate_code, expected in code_cases:
    got = code_unit_test_reward(candidate_code, "add", hidden_tests)
    failures += got != expected
    print(f"[code] {case_name:32s} -> {got}  {'ok' if got == expected else 'FAIL expected ' + str(expected)}")
for case_name, completion, expected in json_cases:
    got = json_schema_reward(completion, schema)
    failures += got != expected
    print(f"[json] {case_name:32s} -> {got}  {'ok' if got == expected else 'FAIL expected ' + str(expected)}")
assert failures == 0, f"{failures} case(s) failed"
print(f"\nall {len(math_cases) + len(code_cases) + len(json_cases)} cases pass")
