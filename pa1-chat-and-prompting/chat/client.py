"""
chat/client.py
Modular chat client for CS 4603 PA-1.
Supports streaming, token budgeting, message history management, and multi-turn tool loops.
"""

from typing import List, Dict, Any, Generator, Optional, Union
import json
import warnings
import tiktoken
import mlflow

from utils.client import get_openai_client, DATABRICKS_ENDPOINT, CONTEXT_LIMITS, MLFLOW_URI
from chat.registry import PromptRegistry
from tools.definitions import TOOLS_LIST

class ChatClient:
    """
    Modular chat client supporting streaming, token budgeting, tool binding, 
    message history management, and prompt registry.
    """
    
    def __init__(
        self,
        model: str = ...,
        system_prompt: str = "You are a helpful assistant.",
        prompts_dir: str = "prompts",
        budgeting: bool = True
    ):
        """
        Initializes the chat engine.
        
        Args:
            model: Model endpoint name (default: DATABRICKS_ENDPOINT).
            system_prompt: System message to set assistant behavior.
            prompts_dir: Path to directory containing YAML prompt templates.
            budgeting: Whether or not to enable Token Budgeting
        """
        # (Task 1.1)
        self.client = get_openai_client()
        self.model = DATABRICKS_ENDPOINT if model is ... or model is None else model
        self.context_limit = CONTEXT_LIMITS.get(self.model, CONTEXT_LIMITS.get("default", 4096))

        # Initialize prompt registry
        self.prompt_registry = PromptRegistry(prompts_dir)
        
        # (Task 1.3): Initialize self.history. Make sure the system prompt is the first message.
        self.system_prompt = system_prompt
        self.history = [{"role": "system", "content": self.system_prompt}]
        
        # (Task 1.4) Token tracking
        self.budgeting = budgeting
        self.cumulative_tokens = 0
        self.token_warning_threshold = 0.8
        self.response_token_reserve = 1024
        # Initialize tiktoken for token counting
        try:
            self.encoding = tiktoken.encoding_for_model(self.model)
        except KeyError:
            self.encoding = tiktoken.get_encoding("cl100k_base")

        # (Task 4.1) Tool management
        self.tools =[]
    
    @mlflow.trace(name="chat_engine_call", span_type="LLM")
    def chat(
        self,
        user_message: str,
        stream: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Union[str, Generator[str, None, None]]:
        """
        Tasks 1.1, 1.2, 1.3, 1.4: Main Chat Loop & Streaming Support
        Sends user message to model, handles token budgeting, history management, and returns response.
        
        Args:
            user_message: The user's message.
            stream: If True, returns a generator yielding token strings.
                   If False, returns the complete response as a single string.
            tools: Optional list of tool definitions to pass to the API.
                  If None, uses self.tools (from bind_tools).
        
        Returns:
            If stream=False: Complete response string.
            If stream=True: Generator yielding token strings as they arrive.
        """
        # TODO (Task 1.1): 
        # Append user_message to self.history
        # Add user message to history
        self.history.append({"role": "user", "content": user_message})

        # TODO (Task 1.4): 
        # Call budget check before making API request
        # Update self.cumulative_tokens with prompt & completion usage
        if self.budgeting:
            self._check_token_budget()

        # Make the standard API call
        # Prepare API call parameters
        api_params = {
            "model": self.model,
            "messages": self.history,
            "stream": stream,
        }

        active_tools = tools if tools is not None else self.tools
        if active_tools:
            api_params["tools"] = active_tools

        # Return the assistant's text response
        # --------

        # TODO (Task 1.2): 
        # Branch logic. If stream=True, return self._stream_response()
        if stream:
            api_params["stream_options"] = {"include_usage": True}
            return self._stream_response(api_params)

        response = self.client.chat.completions.create(**api_params)

        # Extract and append assistant response to history
        assistant_message = response.choices[0].message
        assistant_text = assistant_message.content or ""

        assistant_entry = {
            "role": "assistant",
            "content": assistant_text,
        }

        if getattr(assistant_message, "tool_calls", None):
            assistant_entry["tool_calls"] = [
                tool_call.model_dump() if hasattr(tool_call, "model_dump") else tool_call
                for tool_call in assistant_message.tool_calls
            ]

        # TODO (Task 1.3): 
        # Save the assistant's reply back to history
        self.history.append(assistant_entry)
        # --------
        
        if self.budgeting and getattr(response, "usage", None):
            usage = response.usage
            prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
            completion_tokens = getattr(usage, "completion_tokens", 0) or 0
            self.cumulative_tokens += prompt_tokens + completion_tokens
            self._warn_cumulative_budget()
        # --------
        return assistant_text

    def _truncate_history(self, target_tokens: int):
        """
        Task 1.3: Message History Management
        Truncates the oldest non-system messages to fit within the token budget.
        
        Args:
            target_tokens: Target token count to truncate to.
        """
        # TODO (Task 1.3):
        # Implement FIFO truncation.
        # Hint: Never remove self.history[0] (the system prompt).
        # Hint: Loop until _estimate_history_tokens() <= target_tokens.
        while self._estimate_history_tokens() > target_tokens and len(self.history) > 1:
            self.history.pop(1)
    
    def _check_token_budget(self):
        """
        Task 1.4: Token Budgeting
        Emits a UserWarning at 80% of context limit and truncates proactively if needed.
        """

        # TODO (Task 1.4):
        if not self.budgeting:
            return
        # Token Calculation
        # UserWarning
        # Example of user warning:
        # warning_msg = "This is a warning"
        # warnings.warn(warning_msg, UserWarning)
        current_tokens = self._estimate_history_tokens()
        target_tokens = max(1, self.context_limit - self.response_token_reserve)

        if current_tokens > target_tokens:
            self._truncate_history(target_tokens)
            current_tokens = self._estimate_history_tokens()

        usage_percent = current_tokens / self.context_limit

        # UserWarning
        if usage_percent >= self.token_warning_threshold:
            warning_msg = (
                f"Token usage is {current_tokens}/{self.context_limit} "
                f"({usage_percent * 100:.2f}%) of the context limit."
            )
            warnings.warn(warning_msg, UserWarning)
        
        # Proactively truncate if approaching 90%
        if usage_percent >= 0.9:
            target_tokens = int(self.context_limit * self.token_warning_threshold)
            self._truncate_history(target_tokens)

    def _warn_cumulative_budget(self):
        """Warns when cumulative API usage reaches the configured threshold."""
        if not self.budgeting:
            return

        usage_percent = self.cumulative_tokens / self.context_limit
        if usage_percent >= self.token_warning_threshold:
            warning_msg = (
                f"Cumulative token usage is {self.cumulative_tokens}/{self.context_limit} "
                f"({usage_percent * 100:.2f}%) of the model limit."
            )
            warnings.warn(warning_msg, UserWarning)


    # TODO (Task 4.1):
    def bind_tools(self, tools: List[Dict[str, Any]]):
        """
        Task 4.1: Tool Binding Hooks
        Registers tool schemas to be passed to the LLM in the next API call.
        
        Args:
            tools: List of tool definitions in OpenAI function-calling format.
        """
        
        self.tools = tools or []


    # TODO (Task 4.2): 
    def chat_loop(self, user_message: str, max_turns: int = 5, tools = TOOLS_LIST) -> str:
        """
        Task 4.2: Multi-Turn Tool Loop
        Continuously calls the model and executes tools until a text answer is generated.
        """        
        # Map: Tools to their defintions
        # Bind Tools
        from tools.definitions import calculator, document_lookup

        tool_map = {
            "calculator": calculator,
            "document_lookup": document_lookup,
        }

        self.bind_tools(tools)

        # Implement the multi-turn loop.
        # Hint 1: Call self.chat() without streaming.
        # Hint 2: Check the latest history entry. If it contains 'tool_calls', loop.
        # Hint 3: Extract arguments, call the python function from tool_map, and append using add_tool_result().
        # Hint 4: Stop and return the content when a normal text answer arrives.
        # Hint 5: Return a clear fallback string if max_turns is reached without finishing.
        response_text = self.chat(user_message, stream=False)

        for _ in range(max_turns):
            latest_message = self.history[-1]
            tool_calls = latest_message.get("tool_calls")

            if not tool_calls:
                return latest_message.get("content", response_text) or ""

            for tool_call in tool_calls:
                function_call = tool_call.get("function", {})
                tool_name = function_call.get("name")
                raw_arguments = function_call.get("arguments") or "{}"
                tool_call_id = tool_call.get("id")

                if tool_name not in tool_map:
                    result = f"Error: unknown tool '{tool_name}'."
                    self.add_tool_result(tool_call_id, result)
                    continue

                try:
                    arguments = json.loads(raw_arguments)
                except json.JSONDecodeError as exc:
                    result = f"Error: invalid JSON arguments. {exc}"
                    self.add_tool_result(tool_call_id, result)
                    continue

                validation_error = self._validate_tool_arguments(tool_name, arguments)
                if validation_error:
                    self.add_tool_result(tool_call_id, validation_error)
                    continue

                try:
                    result = tool_map[tool_name](**arguments)
                except Exception as exc:
                    result = f"Error while running tool '{tool_name}': {exc}"

                self.add_tool_result(tool_call_id, str(result))

            if self.budgeting:
                self._check_token_budget()

            api_params = {
                "model": self.model,
                "messages": self.history,
                "stream": False,
            }

            if self.tools:
                api_params["tools"] = self.tools

            response = self.client.chat.completions.create(**api_params)
            assistant_message = response.choices[0].message
            assistant_text = assistant_message.content or ""

            assistant_entry = {
                "role": "assistant",
                "content": assistant_text,
            }

            if getattr(assistant_message, "tool_calls", None):
                assistant_entry["tool_calls"] = [
                    tool_call.model_dump() if hasattr(tool_call, "model_dump") else tool_call
                    for tool_call in assistant_message.tool_calls
                ]

            self.history.append(assistant_entry)

            if self.budgeting and getattr(response, "usage", None):
                usage = response.usage
                prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(usage, "completion_tokens", 0) or 0
                self.cumulative_tokens += prompt_tokens + completion_tokens
                self._warn_cumulative_budget()

        return "Task incomplete: maximum tool calls reached."
    
    # ------------------------------------------------------------------
    # Optional Helpers (Provided)
    # ------------------------------------------------------------------
    
    def _stream_response(self, api_params: Dict[str, Any]) -> Generator[str, None, None]:
        """Handles streaming API response, yielding token strings and updating history."""
        prompt_tokens_estimate = self._estimate_history_tokens()
        response = self.client.chat.completions.create(**api_params)

        collected_chunks = []
        final_usage = None

        for chunk in response:
            if getattr(chunk, "usage", None):
                final_usage = chunk.usage

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            token = getattr(delta, "content", None)

            if token:
                collected_chunks.append(token)
                yield token

        assistant_text = "".join(collected_chunks)

        self.history.append({
            "role": "assistant",
            "content": assistant_text,
        })

        if self.budgeting:
            if final_usage:
                prompt_tokens = getattr(final_usage, "prompt_tokens", 0) or 0
                completion_tokens = getattr(final_usage, "completion_tokens", 0) or 0
                self.cumulative_tokens += prompt_tokens + completion_tokens
            else:
                self.cumulative_tokens += prompt_tokens_estimate + self.get_token_count(assistant_text)
            self._warn_cumulative_budget()


    def add_tool_result(self, tool_call_id: str, result: str):
        """Appends a tool execution result to the conversation history."""
        self.history.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": result,
        })

    def _validate_tool_arguments(self, tool_name: str, arguments: Dict[str, Any]) -> Optional[str]:
        """Validates required tool arguments before executing local functions."""
        if not isinstance(arguments, dict):
            return f"Error: {tool_name} arguments must be a JSON object."

        if tool_name == "calculator":
            expression = arguments.get("expression")
            if not isinstance(expression, str) or not expression.strip():
                return "Error: calculator requires a non-empty expression string."

        if tool_name == "document_lookup":
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                return "Error: document_lookup requires a non-empty query string."

        return None

    def get_token_count(self, text: str) -> int:
        """Returns exact token count using tiktoken, or a rough heuristic fallback."""
        text = text or ""

        try:
            return len(self.encoding.encode(text))
        except Exception:
            return max(1, len(text) // 4)
    
    def _estimate_history_tokens(self) -> int:
        """Estimates total token count of the current message history."""
        total_tokens = 0

        for message in self.history:
            total_tokens += 4
            total_tokens += self.get_token_count(str(message.get("role", "")))
            total_tokens += self.get_token_count(str(message.get("content", "") or ""))

            if "tool_calls" in message:
                total_tokens += self.get_token_count(str(message["tool_calls"]))

            if "tool_call_id" in message:
                total_tokens += self.get_token_count(str(message["tool_call_id"]))

        total_tokens += 2
        return total_tokens
    
    def reset_conversation(self, new_system_prompt: Optional[str] = None):
        """Clears message history (retaining system prompt) and resets token count."""
        if new_system_prompt is not None:
            self.system_prompt = new_system_prompt

        self.history = [{"role": "system", "content": self.system_prompt}]
        self.cumulative_tokens = 0
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Returns a snapshot of current conversation metrics."""
        return {
            "message_count": len(self.history),
            "estimated_tokens": self._estimate_history_tokens(),
            "cumulative_tokens_used": self.cumulative_tokens,
            "context_limit": self.context_limit,
            "context_usage_percent": (self._estimate_history_tokens() / self.context_limit) * 100,
            "available_prompts": self.prompt_registry.list_prompts(),
        }
    
    def use_prompt_template(
        self,
        prompt_name: str,
        stream: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
        loop: bool = False,
        **template_vars
    ) -> Union[str, Generator[str, None, None]]:
        """Convenience method to render a registered template and send it to the model."""
        rendered_prompt = self.prompt_registry.render(prompt_name, **template_vars)
        if not loop:
            return self.chat(rendered_prompt, stream=stream, tools=tools)
        else:
            self.bind_tools(tools)
            return self.chat_loop(rendered_prompt)
