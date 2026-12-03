# Day 15: the ReAct agent loop

## The idea
ReAct (Yao et al. 2022) interleaves **reasoning** and **acting**: the model writes a short thought, calls one tool,
reads what came back, and decides again. That loop is the "environment step" of every agent RL setup that follows
(SWE-bench, τ-bench, the rollout runners in later weeks).

```
task ──► model: thought + ONE tool call ──► workspace executes it ──► observation (truncated to 2,000 chars)
  ▲                                                                          │
  └──────────────── history = every (action, observation) so far ◄───────────┘
          stop when the model calls finish  (terminated)   or after 8 steps  (truncated)
```

Three design rules in `react_agent_loop.py`:
- **The model is the only swappable part.** `run_episode` takes `choose_next_action(task, history) -> AgentAction`:
  a scripted model, a stubborn model and a real LLM all plug into the same loop.
- **Tool arguments are untrusted.** `resolve_inside` refuses any path that escapes the workspace, and `run` has a
  10-second timeout. (A subprocess is still not a sandbox.)
- **Terminated ≠ truncated.** Finishing and running out of steps are different outcomes, the same split
  Gymnasium uses. An RL trainer must not treat "hit the step limit" as "the task ended".

Every step is written to a JSONL trace: thought, tool, arguments, observation, time. The trace lives **outside** the
agent's workspace, so the agent can't edit its own record.

## Run
    python day15_react_agent_loop/react_agent_loop.py
No dependencies and no API key: it runs two fake models. With `LLM_API_KEY` set (and `pip install openai`) it runs a
real model instead, through any OpenAI-compatible chat API: a hosted model, or your own vLLM server via `LLM_BASE_URL`.
That path was **not run here** (no API key). Its request/response handling was checked against a fake client.

## Output (real run)
```
[scripted] {'terminated': True, 'truncated': False, 'steps': 4, 'summary': 'fixed subtract to use a - b'}
   step 0: read_file  {"path": "calculator.py"}                                    -> 'def add(a, b):'
   step 1: write_file {"path": "calculator.py", "content": "def add(a, b):\n    re -> 'wrote 83 characters to calculator.py'
   step 2: run        {"command": "python test_calculator.py"}                     -> 'exit code 0'
   step 3: finish     {"summary": "fixed subtract to use a - b"}                   -> 'episode finished'
[stubborn] {'terminated': False, 'truncated': True, 'steps': 8, 'summary': 'hit max_steps'}
   step 0: read_file  {"path": "../../etc/passwd"}                                 -> "error: PermissionError: path '../../etc/passwd' is outside the workspace"
   step 1: run        {"command": "python test_calculator.py"}                     -> 'exit code 1'
   ...
   step 7: run        {"command": "python test_calculator.py"}                     -> 'exit code 1'
```
- **Scripted model:** it fixes the bug in 4 steps. It's scripted but still *reacts*: step 1's fix is built from
  step 0's observation.
- **Stubborn model:** its path-escape attempt is refused as an observation, not a crash, so the agent can recover.
  It then loops on the same failing command until the step limit truncates it. Real models do this too, and that's
  why `max_steps` exists.

## Dry run: the scripted model through `run_episode`
1. Step 0: `history` is empty, so the model returns `read_file {"path": "calculator.py"}`. `workspace.execute` →
   `resolve_inside("calculator.py")` resolves inside the temp root, so the file text becomes the observation.
   `Step(action, observation)` is appended to `history`, and one JSON line goes to the trace.
2. Step 1: the last action was `read_file`, and its observation contains `return a + b  # subtract`. The model
   builds `fixed_code` by replacing that line with `return a - b  # subtract` and returns `write_file` with it. The
   workspace overwrites the file; observation `"wrote 83 characters to calculator.py"`.
3. Step 2: the last action was `write_file`, so the model returns `run "python test_calculator.py"`.
   `subprocess.run(..., timeout=10)` exits 0; observation `"exit code 0\nall tests passed\n"`.
4. Step 3: the last action was `run` and `"exit code 0"` is in the observation, so the model returns `finish`. The
   loop sets `terminated = True` without executing anything and returns `steps = 4`.

## Read
- Yao et al. 2022, *ReAct: Synergizing Reasoning and Acting in Language Models* (arXiv:2210.03629).
- Yang et al. 2024, *SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering* (arXiv:2405.15793).

*Changes from the original script:*
- *The real-model adapter now uses a generic OpenAI-compatible chat API, configured with `LLM_API_KEY`,
  `LLM_BASE_URL` and `AGENT_MODEL`.*
- *Tool schemas use the plain JSON Schema key `parameters`.*
- *Traces are written to a temporary directory instead of the current directory.*
