"""
Agent module for intervening in Python code execution.

This module provides an Agent class that uses an LLM to monitor and intervene
in the execution of Python code. The agent can modify variables in a shared
namespace and execute arbitrary code at designated monitor() points.
"""

from huggingface_hub import InferenceClient


class Agent:
    """
    LLM-based agent that intervenes in Python code execution.
    
    The agent monitors code execution at designated monitor() points and can:
    - Analyze the current execution state (variables in shared namespace)
    - Execute Python code to modify execution
    - Skip future monitor() calls
    - Exit intervention mode
    """
    
    CONTINUE_COMMAND = "continue"
    EXIT_COMMAND = "exit"
    CONTINUE_PREFIX = "continue"
    CONTINUE_PREFIX_LEN = len(CONTINUE_PREFIX)

    def __init__(self, shared, file_source_code, model_name, api_key_path="token.txt"):
        """
        Initialize the agent with access to shared state and source code.
        
        Args:
            shared: Namespace object containing variables accessible to the agent
            file_source_code: Source code of the file being monitored (for context)
            model_name: Name of the LLM model to use (e.g., "Qwen/Qwen3-Coder-480B")
            api_key_path: Path to file containing the API key (default: "token.txt")
        """
        self.shared = shared
        self.file_source_code = file_source_code
        self.model_name = model_name
        self.exited = False
        self.skip_budget = 0

        self.system_prompt = self._build_system_prompt(file_source_code)
        self.client = self._initialize_client(api_key_path)
        self.messages = [{"role": "user", "content": self.system_prompt}]
        print(f"User: {self.system_prompt}")

    def _build_system_prompt(self, source_code):
        """
        Build the system prompt that instructs the LLM on its role and capabilities.
        
        Args:
            source_code: The source code of the monitored file
            
        Returns:
            A complete system prompt string for the LLM
        """
        preamble = (
            "You are an expert Python developer. You will be given a Python file. "
            "Your task is to first analyze the file and understand what it does.\n"
            "You will then be given the opportunity to intervene in the execution of the file "
            "in order to speed up its execution, improve its performance or otherwise modify its behavior.\n"
            "Your interventions will be requested whenever the file reaches the 'monitor()' function.\n"
            "Each time the code reaches the 'monitor()' function, you will be given the values of variables "
            "in the 'shared' namespace.\n"
            "The 'shared' namespace has an attribute 'info' which is a list of [file_name, line_number] pairs for the current stack.\n"
            "Sometimes the 'shared' namespace may also have an attribute 'human_prompt' which contains a natural language instruction for you to follow.\n"
            "You will have the ability to modify any variables in the 'shared' namespace. "
            "Your output must be exclusively syntactically valid Python code that executes correctly.\n"
            "Do not output any other text or explanation.\n"
            "Do not place your code in markdown code blocks (```).\n"
            "Your output will be run using 'exec()'. Any runtime errors will be shown to you.\n"
            "Commands:\n"
            "  - Type 'continue' to proceed with execution\n"
            "  - Type 'continue{N}' to skip the next N monitor() calls (e.g., 'continue3')\n"
            "  - Type 'exit' to stop intervening\n"
            "  - Otherwise, provide Python code to modify the execution\n"
            "Below is the source code of the file:\n"
        )
        return preamble + "\n\n" + source_code

    def _initialize_client(self, api_key_path):
        """
        Initialize the HuggingFace Inference API client.
        
        Args:
            api_key_path: Path to file containing the API key
            
        Returns:
            InferenceClient instance
            
        Raises:
            RuntimeError: If API key file not found or client initialization fails
        """
        try:
            with open(api_key_path, "r") as f:
                api_key = f.read().strip()
            return InferenceClient(api_key=api_key)
        except FileNotFoundError:
            raise RuntimeError(f"API key file not found: {api_key_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize API client: {e}")

    def intervention(self):
        """
        Main intervention loop called when monitored code reaches a monitor() or intervene() point.
        
        Handles:
        - Prompting for human input if human_prompt flag is set
        - Skipping intervention if skip_budget > 0
        - Sending current shared state to LLM
        - Processing LLM response (continue, skip N, exit, or execute code)
        - Managing conversation history with the LLM
        """
        if self.exited:
            return
        if self.skip_budget > 0:
            self.skip_budget -= 1
            return

        while True:
            if self.shared.human_prompt is not None:
                self.shared.human_prompt = input("User input: ")

            shared_state = str(self.shared)
            self.messages.append({"role": "user", "content": shared_state})
            print(f"User: {shared_state}")

            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=self.messages
                ).choices[0].message.content
            except Exception as e:
                print(f"Error getting response from agent: {e}")
                return

            self.messages.append({"role": "assistant", "content": response})
            print(f"Assistant: {response}")

            response_stripped = response.strip()

            if response_stripped == self.CONTINUE_COMMAND:
                break
            elif response_stripped.startswith(self.CONTINUE_PREFIX):
                try:
                    self.skip_budget = int(response_stripped[self.CONTINUE_PREFIX_LEN:])
                    break
                except ValueError:
                    self._handle_error("Invalid continue command format")
                    continue
            elif response_stripped == self.EXIT_COMMAND:
                self.exited = True
                break
            else:
                self._execute_code(response_stripped)

    def _execute_code(self, code):
        """
        Execute arbitrary Python code in the context of the shared namespace.
        
        Args:
            code: Python code string to execute
            
        Errors are caught and reported back to the LLM via _handle_error.
        """
        try:
            exec(code, {"shared": self.shared})
        except Exception as e:
            self._handle_error(str(e))

    def _handle_error(self, error_message):
        """
        Report an error back to the LLM for correction.
        
        Args:
            error_message: Description of the error that occurred
            
        The error is added to the conversation history so the LLM can learn
        from it and provide corrected code.
        """
        self.messages.append({"role": "user", "content": error_message})
        print(f"User: {error_message}")
