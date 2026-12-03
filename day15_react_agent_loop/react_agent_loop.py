# Minimal ReAct agent loop: the model thinks, calls ONE tool, sees the result, repeats until it calls finish.
# Tool schemas are plain JSON Schema ("parameters"), the format most tool-calling APIs accept.
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

MAX_STEPS = 8
RUN_TIMEOUT_SECONDS = 10
MAX_OBSERVATION_CHARACTERS = 2000

TOOL_SPECS = [
    {"name": "read_file", "description": "Read a text file in the workspace.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Overwrite a file in the workspace with new content.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"]}},
    {"name": "run", "description": "Run a shell command in the workspace (10 s timeout).",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "finish", "description": "Call when the task is done, with a one-line summary.",
     "parameters": {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"]}},
]


@dataclass
class AgentAction:
    thought: str
    tool_name: str
    tool_arguments: dict
    call_id: str = "call_0"


@dataclass
class Step:
    action: AgentAction
    observation: str


@dataclass
class Workspace:
    root: Path
    history: list = field(default_factory=list)

    def resolve_inside(self, relative_path):
        # Trust boundary: the model chooses paths, so refuse anything that escapes the workspace
        resolved = (self.root / relative_path).resolve()
        if not resolved.is_relative_to(self.root.resolve()):
            raise PermissionError(f"path {relative_path!r} is outside the workspace")
        return resolved

    def execute(self, action):
        try:
            if action.tool_name == "read_file":
                return self.resolve_inside(action.tool_arguments["path"]).read_text()
            if action.tool_name == "write_file":
                target = self.resolve_inside(action.tool_arguments["path"])
                target.write_text(action.tool_arguments["content"])
                return f"wrote {len(action.tool_arguments['content'])} characters to {action.tool_arguments['path']}"
            if action.tool_name == "run":
                # shortcut: subprocess in a temp dir is NOT a security sandbox; Day 16 moves this into a container
                finished = subprocess.run(action.tool_arguments["command"], shell=True, cwd=self.root,
                                          capture_output=True, text=True, timeout=RUN_TIMEOUT_SECONDS)
                return f"exit code {finished.returncode}\n{finished.stdout}{finished.stderr}"
            return f"error: unknown tool {action.tool_name!r}. Available: read_file, write_file, run, finish"
        except subprocess.TimeoutExpired:
            return f"error: command timed out after {RUN_TIMEOUT_SECONDS} s"
        except (KeyError, OSError, PermissionError) as problem:
            return f"error: {type(problem).__name__}: {problem}"


def run_episode(task_description, workspace, choose_next_action, trace_path, max_steps=MAX_STEPS):
    """The agent loop. choose_next_action(task_description, history) -> AgentAction is the ONLY model-specific part."""
    with open(trace_path, "w") as trace_file:
        for step_index in range(max_steps):
            started = time.time()
            action = choose_next_action(task_description, workspace.history)
            if action.tool_name == "finish":
                observation, terminated = "episode finished", True
            else:
                observation, terminated = workspace.execute(action)[:MAX_OBSERVATION_CHARACTERS], False
            workspace.history.append(Step(action, observation))
            trace_file.write(json.dumps({
                "step": step_index, "thought": action.thought, "tool": action.tool_name,
                "arguments": action.tool_arguments, "observation": observation[:300],
                "seconds": round(time.time() - started, 3), "terminated": terminated,
            }) + "\n")
            if terminated:
                return {"terminated": True, "truncated": False, "steps": step_index + 1,
                        "summary": action.tool_arguments.get("summary", "")}
    return {"terminated": False, "truncated": True, "steps": max_steps, "summary": "hit max_steps"}


# ---------- model 1: a scripted fake model (no API key needed) that still REACTS to observations ----------

def scripted_fake_model(task_description, history):
    if not history:
        return AgentAction("I should look at the code first.", "read_file", {"path": "calculator.py"})
    last_step = history[-1]
    if last_step.action.tool_name == "read_file":
        if "return a + b  # subtract" in last_step.observation:
            fixed_code = last_step.observation.replace("return a + b  # subtract", "return a - b  # subtract")
            return AgentAction("subtract adds instead of subtracting; fix that line.", "write_file",
                               {"path": "calculator.py", "content": fixed_code})
        return AgentAction("The code looks fine; run the tests to see what fails.", "run", {"command": "python test_calculator.py"})
    if last_step.action.tool_name == "write_file":
        return AgentAction("Re-run the tests to check the fix.", "run", {"command": "python test_calculator.py"})
    if last_step.action.tool_name == "run" and "exit code 0" in last_step.observation:
        return AgentAction("Tests pass, so I am done.", "finish", {"summary": "fixed subtract to use a - b"})
    return AgentAction("Tests still fail; read the code again.", "read_file", {"path": "calculator.py"})


def stubborn_fake_model(task_description, history):
    # Never finishes: shows truncation by max_steps, and a path-escape attempt being refused
    if not history:
        return AgentAction("Let me peek outside the workspace.", "read_file", {"path": "../../etc/passwd"})
    return AgentAction("Run the tests again and hope.", "run", {"command": "python test_calculator.py"})


# ---------- model 2: any OpenAI-compatible chat API: a hosted model, or your own vLLM server ----------
# NOT run in this repo's CI: it needs an API key. Set LLM_API_KEY, optionally LLM_BASE_URL and AGENT_MODEL.

def openai_compatible_model(task_description, history):
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["LLM_API_KEY"], base_url=os.environ.get("LLM_BASE_URL"))
    messages = [{"role": "system", "content": "You fix bugs in a small repo. Think briefly, then call exactly one tool."},
                {"role": "user", "content": task_description}]
    for step in history:  # rebuild the conversation: each step = one tool call + its result
        messages.append({"role": "assistant", "content": step.action.thought or None, "tool_calls": [{
            "id": step.action.call_id, "type": "function",
            "function": {"name": step.action.tool_name, "arguments": json.dumps(step.action.tool_arguments)}}]})
        messages.append({"role": "tool", "tool_call_id": step.action.call_id, "content": step.observation})
    response = client.chat.completions.create(
        model=os.environ.get("AGENT_MODEL", "gpt-4o-mini"), messages=messages, tool_choice="required",
        tools=[{"type": "function", "function": spec} for spec in TOOL_SPECS])
    message = response.choices[0].message
    tool_call = message.tool_calls[0]
    return AgentAction(message.content or "", tool_call.function.name, json.loads(tool_call.function.arguments), tool_call.id)


def create_buggy_workspace():
    root = Path(tempfile.mkdtemp(prefix="react-task-"))
    (root / "calculator.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef subtract(a, b):\n    return a + b  # subtract\n")
    (root / "test_calculator.py").write_text(
        "from calculator import add, subtract\n\n"
        "assert add(2, 3) == 5\nassert subtract(5, 3) == 2, f'subtract(5, 3) returned {subtract(5, 3)}'\n"
        "print('all tests passed')\n")
    return Workspace(root)


TASK_DESCRIPTION = "The tests in test_calculator.py fail. Fix the bug in calculator.py, check the tests pass, then finish."

if __name__ == "__main__":
    use_real_model = os.environ.get("LLM_API_KEY") is not None
    trace_directory = Path(tempfile.mkdtemp(prefix="react-traces-"))  # outside the agent's workspace, so it can't edit its own trace
    for model_name, model_function in ([("llm", openai_compatible_model)] if use_real_model else
                                       [("scripted", scripted_fake_model), ("stubborn", stubborn_fake_model)]):
        workspace = create_buggy_workspace()
        trace_path = trace_directory / f"trace_{model_name}.jsonl"
        result = run_episode(TASK_DESCRIPTION, workspace, model_function, trace_path=trace_path)
        print(f"[{model_name}] {result}")
        for line in open(trace_path):
            record = json.loads(line)
            print(f"   step {record['step']}: {record['tool']:10s} {json.dumps(record['arguments'])[:60]:60s} "
                  f"-> {record['observation'].splitlines()[0] if record['observation'] else ''!r}")
