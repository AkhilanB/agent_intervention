"""
Main orchestration module for the agent intervention system.

This module manages the multiprocessing setup that allows an LLM agent to monitor
and intervene in the execution of a target Python file. It creates a separate
process for the target code and coordinates with the agent via shared state and
synchronization events.
"""

import sys
import runpy
import inspect
from multiprocessing import Process, Event, Manager
from agent import Agent


DEFAULT_MODEL = "Qwen/Qwen3-Coder-480B-A35B-Instruct:fastest"


def parse_arguments():
    """
    Parse command-line arguments.
    
    Returns:
        (file_path, model_name): Tuple of target file path and LLM model name
        
    Expected usage: python3 main.py <file> [model_name]
    """
    if len(sys.argv) < 2:
        print("Usage: python3 main.py <file> [model_name]")
        sys.exit(1)

    file_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_MODEL
    return file_path, model_name


def load_source_code(file_path):
    """
    Load the source code of the target file.
    
    Args:
        file_path: Path to the target file (without .py extension)
        
    Returns:
        String containing the source code
        
    Raises:
        RuntimeError: If the file is not found
    """
    try:
        with open(f"{file_path}.py", "r") as f:
            return f.read()
    except FileNotFoundError:
        raise RuntimeError(f"Source file not found: {file_path}.py")


def create_monitor(shared, manager):
    """
    Create a monitor function that pauses execution and signals the agent.
    
    Args:
        shared: Namespace object shared between target process and agent
        manager: Manager object providing synchronization primitives
        
    Returns:
        A monitor function that can be called from the target code
        
    The monitor function:
    - Clears the human_prompt flag (sets to None)
    - Records current stack info (file name and line number) in shared.info
    - Signals the agent that monitoring is ready
    - Waits for the agent to complete intervention before resuming
    """
    def monitor():
        shared.human_prompt = None
        shared.info = str([[inspect.stack()[i].filename, inspect.stack()[i].lineno] for i in range(1, len(inspect.stack()))])
        manager.monitor_ready_flag.set()
        manager.process_proceed_flag.wait()

    return monitor


def create_intervene(shared, manager):
    """
    Create an intervene function that signals the agent to prompt for human input.
    
    Args:
        shared: Namespace object shared between target process and agent
        manager: Manager object providing synchronization primitives
        
    Returns:
        An intervene function that can be called from the target code
        
    The intervene function:
    - Sets human_prompt flag to True (signals agent to prompt user)
    - Records current stack info in shared.info
    - Signals the agent that intervention is ready
    - Waits for the agent to complete intervention before resuming
    """
    def intervene():
        shared.human_prompt = True
        shared.info = str([[inspect.stack()[i].filename, inspect.stack()[i].lineno] for i in range(1, len(inspect.stack()))])
        manager.monitor_ready_flag.set()
        manager.process_proceed_flag.wait()
    
    return intervene


def run_target_process(file_path, shared, manager):
    """
    Execute the target Python file in a separate process.
    
    Args:
        file_path: Path to the target file module
        shared: Namespace object for sharing state with the agent
        manager: Manager object for synchronization
        
    The target file is executed with:
    - 'shared': A namespace for agent-accessible variables and human prompts
    - 'monitor': A function to call for automatic LLM intervention points
    - 'intervene': A function to call for human-prompted intervention
    - '__manager__': The manager object for synchronization
    """
    intervene = create_intervene(shared, manager)
    monitor = create_monitor(shared, manager)
    runpy.run_module(
        file_path,
        init_globals={"shared": shared, "monitor": monitor, "intervene": intervene, "__manager__": manager},
        run_name="__main__",
    )


def main():
    """
    Main entry point that orchestrates the agent intervention system.
    
    Workflow:
    1. Parse command-line arguments (target file and optional model name)
    2. Load the source code of the target file
    3. Create a multiprocessing Manager for shared state and synchronization
    4. Start the target process in a separate process
    5. Create an Agent instance to monitor and intervene
    6. Run the main loop:
       - Wait for target process to reach a monitor() or intervene() point
       - Call agent.intervention() to process the intervention (with optional human input)
       - Resume target process execution
    7. Handle cleanup on completion or interruption
    """
    if __name__ != "__main__":
        raise RuntimeError("Do not import this file!")

    file_path, model_name = parse_arguments()
    file_source_code = load_source_code(file_path)

    with Manager() as manager:
        shared = manager.Namespace()
        manager.process_proceed_flag = Event()
        manager.process_proceed_flag.set()
        manager.monitor_ready_flag = Event()
        manager.monitor_ready_flag.clear()

        process = Process(target=run_target_process, args=(file_path, shared, manager))
        process.start()

        agent = Agent(shared, file_source_code, model_name)

        try:
            while process.is_alive():
                manager.process_proceed_flag.clear()
                manager.monitor_ready_flag.wait(timeout=5.0)
                agent.intervention()
                manager.monitor_ready_flag.clear()
                manager.process_proceed_flag.set()

            process.join(timeout=5.0)
        except KeyboardInterrupt:
            print("\nInterrupted by user")
            process.terminate()
            process.join(timeout=5.0)
        except Exception as e:
            print(f"Error during execution: {e}")
            process.terminate()
            process.join(timeout=5.0)
            raise


if __name__ == "__main__":
    main()