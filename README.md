# Agent Intervention

A system that enables LLM agents and human users to monitor and intervene in the execution of Python code. The agent can observe the state of variables at designated intervention points and execute arbitrary Python code to modify execution behavior, skip iterations, or exit intervention mode. Alternatively, human users can provide natural language instructions at intervention points.

## Setup

1. Obtain a Hugging Face API key for the LLM model (e.g., from <https://huggingface.co/settings/tokens>)
2. Place your API key in a file named `token.txt` in the project root directory
3. Install dependencies:

```bash
pip install huggingface-hub numpy
```

For running the linear programming example, you'll also need:

```bash
pip install highspy
```

## How to use

### Running the system

```bash
python3 main.py <target_file> [model_name]
```

- `<target_file>`: Path to the Python file to monitor (without .py extension)
- `[model_name]`: Optional LLM model name (default: "Qwen/Qwen3-Coder-480B-A35B-Instruct:fastest")

### Shared namespace

The `shared` namespace is a multiprocessing-safe object that contains all variables the agent can observe and modify. When the target code calls `monitor()` or `intervene()`, the current state of the `shared` namespace is sent to the LLM agent. The agent can then execute Python code to modify any variables in `shared`, allowing it to guide the execution of the target program.

### Monitor function

The `monitor()` function acts as an automatic intervention point in the target code. When called, it:

- Records the current stack information in `shared.info`
- Signals the agent to intervene
- Waits for the agent to complete its intervention before resuming

### Intervene function

The `intervene()` function acts as a human-prompted intervention point in the target code. When called, it:

- Queries the user for a human instruction and provides it to the agent
- Records the current stack information in `shared.info`
- Signals the agent to intervene
- Waits for the agent to complete its intervention before resuming

## Example

The `test_lp.py` file demonstrates the system with a revised simplex algorithm for solving a linear programming problem. The problem is the classic rail507 problem from the MIPLIB benchmark suite: it concerns scheduling of a railway crew. The algorithm includes monitor points at key decision steps:

- After computing reduced costs
- After selecting the entering variable
- After computing step ratios

An LLM agent can intervene at these points to:

- Analyze the current optimization state
- Guide variable selection
- Modify the allowed entering variables
- Skip iterations to accelerate convergence
- Or simply observe the optimization process
