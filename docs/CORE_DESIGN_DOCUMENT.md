# Building a Coding Agent: Design Document

*An educational deep-dive into the `vibe/core` module for AI engineers*

This document explains the design decisions, patterns, and implementation details of the Mistral Vibe agent's core module. If you're building your own coding agent, this will serve as a practical reference for the architectural decisions you'll face.

---

## Table of Contents

1. [Introduction: What Makes a Coding Agent](#1-introduction-what-makes-a-coding-agent)
2. [The Public API: Keep It Minimal](#2-the-public-api-keep-it-minimal)
3. [The Agent: Heart of the System](#3-the-agent-heart-of-the-system)
4. [Type System: Events and Messages](#4-type-system-events-and-messages)
5. [Configuration: Flexibility Without Complexity](#5-configuration-flexibility-without-complexity)
6. [Tool System: Extensible by Design](#6-tool-system-extensible-by-design)
7. [LLM Backend: Provider Abstraction](#7-llm-backend-provider-abstraction)
8. [Middleware: Control Flow Without Coupling](#8-middleware-control-flow-without-coupling)
9. [Agent Modes: Permission Strategies](#9-agent-modes-permission-strategies)
10. [Session Management: Persistence and Recovery](#10-session-management-persistence-and-recovery)
11. [System Prompt: Context is Everything](#11-system-prompt-context-is-everything)
12. [Key Patterns and Lessons](#12-key-patterns-and-lessons)

---

## 1. Introduction: What Makes a Coding Agent

A coding agent is fundamentally different from a chatbot. It needs to:

1. **Execute actions** - Run commands, read/write files, interact with APIs
2. **Maintain context** - Track conversation state, tool outputs, project structure
3. **Handle permissions** - Know when to ask for approval vs. auto-execute
4. **Manage resources** - Token limits, cost limits, context window management
5. **Be extensible** - Support new tools, providers, and capabilities

The `vibe/core` module addresses each of these concerns through distinct subsystems that we'll explore in detail.

---

## 2. The Public API: Keep It Minimal

**File**: `__init__.py` (6 lines)

```python
__all__ = ["run_programmatic"]
from vibe.core.programmatic import run_programmatic
```

### Design Decision: Single Export

The entire core module exposes exactly **one function**: `run_programmatic()`. This is intentional.

**Why this matters for your agent:**

1. **Stable contract** - Internal refactoring won't break consumers
2. **Clear entry point** - Users don't need to understand the internals
3. **Testability** - One function to mock for integration tests

### The Programmatic Interface

**File**: `programmatic.py` (66 lines)

```python
def run_programmatic(
    config: VibeConfig,
    prompt: str,
    max_turns: int | None = None,
    max_price: float | None = None,
    output_format: OutputFormat = OutputFormat.TEXT,
    previous_messages: list[LLMMessage] | None = None,
    mode: AgentMode = AgentMode.AUTO_APPROVE,
) -> str | None:
```

This function:
1. Creates an `Agent` instance with the provided configuration
2. Optionally loads previous session messages (for continuation)
3. Runs the agent's `act()` method as an async generator
4. Formats and returns the final output

**Key insight**: The programmatic mode defaults to `AUTO_APPROVE` because scripted usage typically wants unattended execution. Interactive CLI usage would use `DEFAULT` mode instead.

---

## 3. The Agent: Heart of the System

**File**: `agent.py` (963 lines)

The `Agent` class is the orchestrator. Understanding its structure is crucial.

### Constructor: Dependency Injection

```python
def __init__(
    self,
    config: VibeConfig,
    mode: AgentMode = AgentMode.DEFAULT,
    message_observer: Callable[[LLMMessage], None] | None = None,
    max_turns: int | None = None,
    max_price: float | None = None,
    backend: BackendLike | None = None,
    enable_streaming: bool = False,
) -> None:
```

**Design decisions:**

1. **Config object, not individual params** - A single `VibeConfig` object carries all settings. This prevents parameter explosion as features grow.

2. **Optional backend injection** - Allows testing with mock backends or using custom LLM providers without modifying agent code.

3. **Message observer pattern** - The `message_observer` callback enables real-time UI updates without the agent knowing about the UI layer.

4. **Lazy backend creation** - `backend_factory` pattern allows deferred initialization:
   ```python
   self.backend_factory = lambda: backend or self._select_backend()
   self.backend = self.backend_factory()
   ```

### The Conversation Loop

The core of any agent is its conversation loop. Here's the actual implementation:

```python
async def _conversation_loop(self, user_msg: str) -> AsyncGenerator[BaseEvent]:
    self.messages.append(LLMMessage(role=Role.user, content=user_msg))
    self.stats.steps += 1

    try:
        should_break_loop = False
        while not should_break_loop:
            # 1. Run middleware BEFORE the LLM turn
            result = await self.middleware_pipeline.run_before_turn(self._get_context())
            async for event in self._handle_middleware_result(result):
                yield event
            if result.action == MiddlewareAction.STOP:
                return

            # 2. Perform the LLM turn (call API + execute tools)
            self.stats.steps += 1
            async for event in self._perform_llm_turn():
                yield event

            # 3. Check if we should continue
            last_message = self.messages[-1]
            should_break_loop = (
                last_message.role != Role.tool
                and self._last_chunk is not None
                and self._last_chunk.finish_reason is not None
            )

            # 4. Run middleware AFTER the turn
            after_result = await self.middleware_pipeline.run_after_turn(self._get_context())
            async for event in self._handle_middleware_result(after_result):
                yield event
    finally:
        # 5. Always save the interaction, even on error
        await self.interaction_logger.save_interaction(...)
```

**Critical insights:**

1. **Loop termination** - The loop continues until the LLM's last message isn't a tool response AND has a `finish_reason`. This means tool calls trigger another iteration.

2. **Middleware integration** - Before and after every turn, middleware can stop execution, inject messages, or trigger compaction.

3. **Event streaming** - Using `AsyncGenerator[BaseEvent]` lets callers react to each step (UI updates, logging, etc.) without blocking.

4. **Guaranteed persistence** - The `finally` block ensures session data is saved even if an error occurs mid-conversation.

### Tool Execution Flow

```python
async def _handle_tool_calls(self, resolved: ResolvedMessage) -> AsyncGenerator[...]:
    # Handle failed tool calls first
    for failed in resolved.failed_calls:
        yield ToolResultEvent(error=error_msg, ...)
        self.stats.tool_calls_failed += 1
        self.messages.append(...)  # Add error to conversation

    # Process successful tool calls
    for tool_call in resolved.tool_calls:
        yield ToolCallEvent(...)  # Notify that we're about to call a tool

        # Permission check
        decision = await self._should_execute_tool(tool_instance, args, tool_call_id)

        if decision.verdict == ToolExecutionResponse.SKIP:
            self.stats.tool_calls_rejected += 1
            yield ToolResultEvent(skipped=True, skip_reason=decision.feedback, ...)
            continue

        # Actually execute the tool
        self.stats.tool_calls_agreed += 1
        try:
            result_model = await tool_instance.invoke(**tool_call.args_dict)
            yield ToolResultEvent(result=result_model, ...)
            self.stats.tool_calls_succeeded += 1
        except (ToolError, ToolPermissionError) as exc:
            yield ToolResultEvent(error=error_msg, ...)
            self.stats.tool_calls_failed += 1
```

**Key design patterns:**

1. **Explicit statistics** - Every code path updates stats. This enables cost tracking, debugging, and analytics.

2. **Two-phase tool handling** - Failed calls (unknown tool, invalid args) are handled separately from permission-denied or runtime errors.

3. **Cancellation awareness** - `asyncio.CancelledError` and `KeyboardInterrupt` are caught and recorded, allowing graceful shutdown.

---

## 4. Type System: Events and Messages

**File**: `types.py` (257 lines)

### Event Types

Events are how the agent communicates with the outside world:

```python
class BaseEvent(BaseModel, ABC):
    """Abstract base class for all agent events."""

class AssistantEvent(BaseEvent):
    content: str
    stopped_by_middleware: bool = False

class ToolCallEvent(BaseEvent):
    tool_name: str
    tool_class: type[BaseTool]
    args: BaseModel
    tool_call_id: str

class ToolResultEvent(BaseEvent):
    tool_name: str
    result: BaseModel | None = None
    error: str | None = None
    skipped: bool = False
    skip_reason: str | None = None
    duration: float | None = None
```

**Why events instead of callbacks?**

1. **Decoupling** - The agent doesn't need to know who's listening
2. **Serialization** - Events can be logged, replayed, or sent over network
3. **Type safety** - Each event type has specific fields, validated by Pydantic

### Message Types

The LLM message format follows OpenAI's schema with a Pydantic wrapper:

```python
class LLMMessage(BaseModel):
    role: Role                          # system, user, assistant, tool
    content: Content | None = None      # String with automatic list flattening
    tool_calls: list[ToolCall] | None   # For assistant messages with tool use
    name: str | None = None             # Tool name for tool responses
    tool_call_id: str | None = None     # Links tool responses to calls
```

**Clever content handling:**

```python
def _content_before(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        # Handle multimodal content blocks
        parts = [p.get("text", str(p)) for p in v if isinstance(p, dict)]
        return "\n".join(parts)
    return str(v)

Content = Annotated[str, BeforeValidator(_content_before)]
```

This automatically normalizes list-based content (like `[{"type": "text", "text": "..."}]`) into a plain string, simplifying downstream handling.

### Statistics Tracking

```python
class AgentStats(BaseModel):
    steps: int = 0
    session_prompt_tokens: int = 0
    session_completion_tokens: int = 0
    tool_calls_agreed: int = 0
    tool_calls_rejected: int = 0
    tool_calls_failed: int = 0
    tool_calls_succeeded: int = 0
    context_tokens: int = 0
    # ... pricing fields ...

    @computed_field
    @property
    def session_cost(self) -> float:
        """Calculate total session cost in dollars."""
        input_cost = (self.session_prompt_tokens / 1_000_000) * self.input_price_per_million
        output_cost = (self.session_completion_tokens / 1_000_000) * self.output_price_per_million
        return input_cost + output_cost
```

**Why computed fields?** - Using Pydantic's `@computed_field` means `session_cost` is automatically serialized when you dump the model, but it's always calculated from source data rather than stored separately.

---

## 5. Configuration: Flexibility Without Complexity

**File**: `config.py` (564 lines)

### The VibeConfig Class

```python
class VibeConfig(BaseSettings):
    active_model: str = "devstral-2"
    vim_keybindings: bool = False
    auto_compact_threshold: int = 200_000
    instructions: str = ""
    workdir: Path | None = Field(default=None, exclude=True)
    system_prompt_id: str = "cli"
    # ... many more ...

    providers: list[ProviderConfig] = Field(default_factory=lambda: list(DEFAULT_PROVIDERS))
    models: list[ModelConfig] = Field(default_factory=lambda: list(DEFAULT_MODELS))
    tools: dict[str, BaseToolConfig] = Field(default_factory=dict)
    mcp_servers: list[MCPServer] = Field(default_factory=list)

    model_config = SettingsConfigDict(
        env_prefix="VIBE_",
        case_sensitive=False,
        extra="ignore"
    )
```

### Multi-Source Configuration

The configuration supports multiple sources with clear priority:

```python
@classmethod
def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                dotenv_settings, file_secret_settings):
    return (
        init_settings,           # 1. Highest: programmatic overrides
        env_settings,            # 2. Environment variables (VIBE_*)
        TomlFileSettingsSource,  # 3. TOML config file
        file_secret_settings,    # 4. Secret files (lowest priority)
    )
```

**Practical tip**: Pydantic Settings gives you this for free. Environment variables (`VIBE_ACTIVE_MODEL`) automatically override file config.

### TOML File Source

Custom settings source for loading from TOML:

```python
class TomlFileSettingsSource(PydanticBaseSettingsSource):
    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self.toml_data = self._load_toml()

    def _load_toml(self) -> dict[str, Any]:
        try:
            with CONFIG_FILE.path.open("rb") as f:
                return tomllib.load(f)
        except FileNotFoundError:
            return {}
```

### Validation: Fail Fast

```python
@model_validator(mode="after")
def _check_api_key(self) -> VibeConfig:
    try:
        active_model = self.get_active_model()
        provider = self.get_provider_for_model(active_model)
        if provider.api_key_env_var and not os.getenv(provider.api_key_env_var):
            raise MissingAPIKeyError(provider.api_key_env_var, provider.name)
    except ValueError:
        pass  # Model not found, will fail elsewhere
    return self
```

**Why model validators?** - They run after all fields are set, letting you check cross-field constraints like "if model X is selected, provider Y's API key must exist."

---

## 6. Tool System: Extensible by Design

The tool system is where coding agents diverge from simple chatbots. Let's understand it deeply.

### Base Tool Class

**File**: `tools/base.py` (284 lines)

```python
class BaseTool[
    ToolArgs: BaseModel,
    ToolResult: BaseModel,
    ToolConfig: BaseToolConfig,
    ToolState: BaseToolState,
](ABC):
    description: ClassVar[str] = "..."
    prompt_path: ClassVar[Path] | None = None

    def __init__(self, config: ToolConfig, state: ToolState) -> None:
        self.config = config
        self.state = state

    @abstractmethod
    async def run(self, args: ToolArgs) -> ToolResult:
        """Invoke the tool with the given arguments. This method must be async."""
        ...
```

**Why four type parameters?**

1. **ToolArgs** - Pydantic model for validated input arguments
2. **ToolResult** - Pydantic model for structured output
3. **ToolConfig** - Tool-specific configuration (timeouts, permissions, etc.)
4. **ToolState** - Mutable state that persists across calls

This gives you **full type safety** throughout the tool system.

### Automatic Schema Generation

```python
@classmethod
def get_parameters(cls) -> dict[str, Any]:
    args_model, _ = cls._get_tool_args_results()
    schema = args_model.model_json_schema()
    schema.pop("title", None)  # Clean up for LLM consumption
    return schema
```

When you define:
```python
class BashArgs(BaseModel):
    command: str
    timeout: int | None = Field(default=None, description="Override default timeout")
```

The tool automatically generates the JSON Schema that the LLM needs to call it correctly.

### Example: The Bash Tool

**File**: `tools/builtins/bash.py` (286 lines)

```python
class BashToolConfig(BaseToolConfig):
    permission: ToolPermission = ToolPermission.ASK
    max_output_bytes: int = Field(default=16_000)
    default_timeout: int = Field(default=30)
    allowlist: list[str] = Field(default_factory=_get_default_allowlist)
    denylist: list[str] = Field(default_factory=_get_default_denylist)

class Bash(BaseTool[BashArgs, BashResult, BashToolConfig, BaseToolState]):
    description: ClassVar[str] = "Run a one-off bash command and capture its output."

    def check_allowlist_denylist(self, args: BashArgs) -> ToolPermission | None:
        """Custom permission logic based on command content."""
        command_parts = re.split(r"(?:&&|\|\||;|\|)", args.command)

        # Check each part of piped/chained commands
        for part in command_parts:
            if any(part.startswith(pattern) for pattern in self.config.denylist):
                return ToolPermission.NEVER

        if all(is_allowlisted(part) for part in command_parts):
            return ToolPermission.ALWAYS

        return None  # Fall through to normal permission check

    async def run(self, args: BashArgs) -> BashResult:
        proc = await asyncio.create_subprocess_shell(
            args.command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=self.config.effective_workdir,
            env=_get_base_env(),
            start_new_session=True,  # For process group management
        )
        # ... handle output and timeout ...
```

**Critical implementation details:**

1. **Process groups** - `start_new_session=True` creates a new process group, enabling clean kill of command + all children on timeout.

2. **Environment hardening** - `_get_base_env()` sets `CI=true`, `NO_COLOR=1`, etc. to prevent interactive prompts and make output deterministic.

3. **Allowlist/denylist** - Commands like `git status` auto-approve, while `vim`, `nano`, etc. auto-deny to prevent hanging.

### Tool Manager: Discovery and Lifecycle

**File**: `tools/manager.py` (272 lines)

```python
class ToolManager:
    def __init__(self, config: VibeConfig) -> None:
        self._config = config
        self._instances: dict[str, BaseTool] = {}  # Lazy instance cache
        self._search_paths = self._compute_search_paths(config)

        # Discover all tool classes at startup
        self._available: dict[str, type[BaseTool]] = {
            cls.get_name(): cls
            for cls in self._iter_tool_classes(self._search_paths)
        }
        self._integrate_mcp()  # Add MCP server tools

    def get(self, tool_name: str) -> BaseTool:
        """Get a tool instance, creating it lazily on first call."""
        if tool_name in self._instances:
            return self._instances[tool_name]

        tool_class = self._available[tool_name]
        tool_config = self.get_tool_config(tool_name)
        self._instances[tool_name] = tool_class.from_config(tool_config)
        return self._instances[tool_name]
```

**Lazy instantiation matters because:**
1. Some tools have expensive initialization (MCP connections, file indexing)
2. Most conversations only use a few tools
3. State is per-session, not per-call

### Dynamic Tool Discovery

```python
@staticmethod
def _iter_tool_classes(search_paths: list[Path]) -> Iterator[type[BaseTool]]:
    for base in search_paths:
        for path in base.rglob("*.py"):
            if path.name.startswith("_"):
                continue

            # Dynamic import
            spec = importlib.util.spec_from_file_location(module_name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)

            # Find BaseTool subclasses
            for obj in vars(module).values():
                if (inspect.isclass(obj) and
                    issubclass(obj, BaseTool) and
                    obj is not BaseTool and
                    not inspect.isabstract(obj)):
                    yield obj
```

This enables users to drop a `.py` file in `~/.config/vibe/tools/` and it's automatically available.

---

## 7. LLM Backend: Provider Abstraction

### The Protocol

**File**: `llm/types.py` (121 lines)

```python
class BackendLike(Protocol):
    """Port protocol for dependency-injectable LLM backends."""

    async def __aenter__(self) -> BackendLike: ...
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None: ...

    async def complete(
        self, *, model, messages, temperature, tools, max_tokens,
        tool_choice, extra_headers
    ) -> LLMChunk: ...

    def complete_streaming(self, *, ...) -> AsyncGenerator[LLMChunk, None]: ...

    async def count_tokens(self, *, ...) -> int: ...
```

**Why a Protocol (not ABC)?**

1. **Structural typing** - Any class with these methods works, no inheritance required
2. **Async context manager** - Required for connection pooling, rate limiting, etc.
3. **Clear contract** - Three methods: complete, stream, count tokens

### Mistral Backend Implementation

**File**: `llm/backend/mistral.py` (333 lines)

```python
class MistralBackend:
    def __init__(self, provider: ProviderConfig, timeout: float = 720.0) -> None:
        self._client: mistralai.Mistral | None = None
        self._provider = provider
        self._mapper = MistralMapper()  # Type conversion helper
        self._api_key = os.getenv(self._provider.api_key_env_var)

    async def __aenter__(self) -> MistralBackend:
        self._client = mistralai.Mistral(
            api_key=self._api_key,
            server_url=self._server_url,
            timeout_ms=int(self._timeout * 1000),
        )
        await self._client.__aenter__()
        return self

    async def complete(self, *, model, messages, temperature, tools, ...):
        response = await self._get_client().chat.complete_async(
            model=model.name,
            messages=[self._mapper.prepare_message(msg) for msg in messages],
            tools=[self._mapper.prepare_tool(tool) for tool in tools] if tools else None,
            # ...
        )

        return LLMChunk(
            message=LLMMessage(
                role=Role.assistant,
                content=self._mapper.parse_content(response.choices[0].message.content),
                tool_calls=self._mapper.parse_tool_calls(response.choices[0].message.tool_calls),
            ),
            usage=LLMUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
            ),
        )
```

**The Mapper pattern:**

The `MistralMapper` class handles type conversion between internal types and SDK types:

```python
class MistralMapper:
    def prepare_message(self, msg: LLMMessage) -> mistralai.Messages:
        match msg.role:
            case Role.system:
                return mistralai.SystemMessage(role="system", content=msg.content)
            case Role.user:
                return mistralai.UserMessage(role="user", content=msg.content)
            # ...
```

This isolates SDK-specific code and makes it easy to support provider variations.

### Backend Factory

**File**: `llm/backend/factory.py`

```python
BACKEND_FACTORY = {
    Backend.MISTRAL: MistralBackend,
    Backend.GENERIC: GenericBackend,
}
```

Adding a new provider is straightforward:
1. Implement the `BackendLike` protocol
2. Add to the factory map
3. Configure in `providers` list

---

## 8. Middleware: Control Flow Without Coupling

**File**: `middleware.py` (220 lines)

Middleware is how you add cross-cutting concerns without polluting the main loop.

### The Protocol

```python
class ConversationMiddleware(Protocol):
    async def before_turn(self, context: ConversationContext) -> MiddlewareResult: ...
    async def after_turn(self, context: ConversationContext) -> MiddlewareResult: ...
    def reset(self, reset_reason: ResetReason = ResetReason.STOP) -> None: ...

class MiddlewareAction(StrEnum):
    CONTINUE = auto()      # Proceed normally
    STOP = auto()          # End conversation
    COMPACT = auto()       # Trigger context compaction
    INJECT_MESSAGE = auto() # Add a message to conversation
```

### Built-in Middleware

**Turn Limit:**
```python
class TurnLimitMiddleware:
    def __init__(self, max_turns: int) -> None:
        self.max_turns = max_turns

    async def before_turn(self, context: ConversationContext) -> MiddlewareResult:
        if context.stats.steps - 1 >= self.max_turns:
            return MiddlewareResult(
                action=MiddlewareAction.STOP,
                reason=f"Turn limit of {self.max_turns} reached",
            )
        return MiddlewareResult()
```

**Price Limit:**
```python
class PriceLimitMiddleware:
    async def before_turn(self, context: ConversationContext) -> MiddlewareResult:
        if context.stats.session_cost > self.max_price:
            return MiddlewareResult(
                action=MiddlewareAction.STOP,
                reason=f"Price limit exceeded: ${context.stats.session_cost:.4f}",
            )
        return MiddlewareResult()
```

**Auto-Compact:**
```python
class AutoCompactMiddleware:
    async def before_turn(self, context: ConversationContext) -> MiddlewareResult:
        if context.stats.context_tokens >= self.threshold:
            return MiddlewareResult(
                action=MiddlewareAction.COMPACT,
                metadata={"old_tokens": context.stats.context_tokens},
            )
        return MiddlewareResult()
```

**Plan Mode:**
```python
class PlanModeMiddleware:
    async def before_turn(self, context: ConversationContext) -> MiddlewareResult:
        if not self._is_plan_mode():
            return MiddlewareResult()
        return MiddlewareResult(
            action=MiddlewareAction.INJECT_MESSAGE,
            message=PLAN_MODE_REMINDER  # "Don't execute, just plan..."
        )
```

### The Pipeline

```python
class MiddlewarePipeline:
    def __init__(self) -> None:
        self.middlewares: list[ConversationMiddleware] = []

    def add(self, middleware: ConversationMiddleware) -> MiddlewarePipeline:
        self.middlewares.append(middleware)
        return self  # Fluent API

    async def run_before_turn(self, context) -> MiddlewareResult:
        messages_to_inject = []

        for mw in self.middlewares:
            result = await mw.before_turn(context)
            if result.action == MiddlewareAction.INJECT_MESSAGE:
                messages_to_inject.append(result.message)
            elif result.action in {MiddlewareAction.STOP, MiddlewareAction.COMPACT}:
                return result  # Short-circuit

        # Combine all injected messages
        if messages_to_inject:
            return MiddlewareResult(
                action=MiddlewareAction.INJECT_MESSAGE,
                message="\n\n".join(messages_to_inject)
            )
        return MiddlewareResult()
```

**Design insight**: INJECT_MESSAGE actions are combined, but STOP/COMPACT actions short-circuit. This lets multiple middleware inject content while respecting hard limits.

---

## 9. Agent Modes: Permission Strategies

**File**: `modes.py` (109 lines)

Modes provide pre-packaged permission configurations:

```python
class AgentMode(StrEnum):
    DEFAULT = auto()
    AUTO_APPROVE = auto()
    PLAN = auto()
    ACCEPT_EDITS = auto()

MODE_CONFIGS: dict[AgentMode, ModeConfig] = {
    AgentMode.DEFAULT: ModeConfig(
        display_name="Default",
        description="Requires approval for tool executions",
        safety=ModeSafety.NEUTRAL,
        auto_approve=False,
    ),
    AgentMode.PLAN: ModeConfig(
        display_name="Plan",
        description="Read-only mode for exploration",
        safety=ModeSafety.SAFE,
        auto_approve=True,
        config_overrides={"enabled_tools": ["grep", "read_file", "todo"]},
    ),
    AgentMode.ACCEPT_EDITS: ModeConfig(
        display_name="Accept Edits",
        description="Auto-approves file edits only",
        safety=ModeSafety.DESTRUCTIVE,
        auto_approve=False,
        config_overrides={
            "tools": {
                "write_file": {"permission": "always"},
                "search_replace": {"permission": "always"},
            }
        },
    ),
    AgentMode.AUTO_APPROVE: ModeConfig(
        display_name="Auto Approve",
        description="Auto-approves all tools",
        safety=ModeSafety.YOLO,
        auto_approve=True,
    ),
}
```

**Key insight**: Modes work by applying `config_overrides` to the base config. PLAN mode doesn't disable tools—it enables *only* safe ones. This is more secure than a denylist approach.

---

## 10. Session Management: Persistence and Recovery

**File**: `interaction_logger.py` (246 lines)

### Session Structure

```python
class InteractionLogger:
    async def save_interaction(self, messages, stats, config, tool_manager):
        interaction_data = {
            "metadata": {
                "session_id": self.session_id,
                "start_time": self.session_start_time,
                "end_time": datetime.now().isoformat(),
                "git_commit": self._get_git_commit(),
                "git_branch": self._get_git_branch(),
                "username": self._get_username(),
                "stats": stats.model_dump(),
                "tools_available": [...],  # Tool schemas
                "agent_config": config.model_dump(),
            },
            "messages": [m.model_dump() for m in messages],
        }

        async with aiofiles.open(self.filepath, "w") as f:
            await f.write(json.dumps(interaction_data, indent=2))
```

**What gets saved:**
- Full message history (including system prompt, tool calls/results)
- Git context (commit, branch) for debugging
- All tool schemas available during session
- Complete config snapshot
- Statistics (tokens, costs, tool call counts)

### Session Recovery

```python
@staticmethod
def load_session(filepath: Path) -> tuple[list[LLMMessage], dict[str, Any]]:
    with filepath.open("r") as f:
        data = json.loads(f.read())
    messages = [LLMMessage.model_validate(msg) for msg in data.get("messages", [])]
    metadata = data.get("metadata", {})
    return messages, metadata
```

This enables:
1. **Session continuation** - Resume interrupted work
2. **Debugging** - Replay exact conversation state
3. **Analytics** - Track usage patterns, costs, success rates

---

## 11. System Prompt: Context is Everything

**File**: `system_prompt.py` (422 lines)

The system prompt is where agent behavior is defined.

### Dynamic Construction

```python
def get_universal_system_prompt(tool_manager: ToolManager, config: VibeConfig) -> str:
    sections = [config.system_prompt]  # Base prompt from config

    if config.include_commit_signature:
        sections.append(_add_commit_signature())

    if config.include_model_info:
        sections.append(f"Your model name is: `{config.active_model}`")

    if config.include_prompt_detail:
        sections.append(_get_os_system_prompt())

        # Add tool-specific prompts
        active_tools = get_active_tool_classes(tool_manager, config)
        for tool_class in active_tools:
            if prompt := tool_class.get_tool_prompt():
                tool_prompts.append(prompt)

        # Add user instructions
        user_instructions = config.instructions.strip() or _load_user_instructions()
        if user_instructions:
            sections.append(user_instructions)

    if config.include_project_context:
        context = ProjectContextProvider(
            config=config.project_context,
            root_path=config.effective_workdir
        ).get_full_context()
        sections.append(context)

    return "\n\n".join(sections)
```

### Project Context

The `ProjectContextProvider` automatically gathers:

```python
def get_full_context(self) -> str:
    structure = self.get_directory_structure()  # Tree view
    git_status = self.get_git_status()          # Branch, commits, changes

    return template.format(
        structure=structure,
        abs_path=self.root_path,
        git_status=git_status,
    )
```

**Safety features:**
- Respects `.gitignore` patterns
- Limits depth (`max_depth: 3`) and file count (`max_files: 1000`)
- Timeout protection (`timeout_seconds: 2.0`)
- Detects "dangerous" directories (like root `/` or home `~`)

---

## 12. Key Patterns and Lessons

### 1. Event-Driven Architecture

```python
async def act(self, msg: str) -> AsyncGenerator[BaseEvent]:
    async for event in self._conversation_loop(msg):
        yield event
```

**Why**: Decouples the agent from UI, logging, and other consumers. Multiple listeners can react to the same event stream.

### 2. Protocol-Based Abstraction

```python
class BackendLike(Protocol):
    async def complete(self, ...) -> LLMChunk: ...
```

**Why**: Enables testing with mocks, swapping providers without code changes, and future extensibility.

### 3. Pydantic Everywhere

Every data structure uses Pydantic:
- **Validation** - Catch errors early
- **Serialization** - JSON/dict conversion built-in
- **Schema generation** - Tool parameters auto-generated
- **Immutability** - `model_config = ConfigDict(frozen=True)`

### 4. Lazy Instantiation

```python
def get(self, tool_name: str) -> BaseTool:
    if tool_name not in self._instances:
        self._instances[tool_name] = tool_class.from_config(config)
    return self._instances[tool_name]
```

**Why**: Not all tools are used. Defer expensive initialization until needed.

### 5. Middleware for Cross-Cutting Concerns

Instead of:
```python
if self.stats.steps > max_turns:
    return  # Buried in main loop
```

Use:
```python
pipeline.add(TurnLimitMiddleware(max_turns))
```

**Why**: Separable, testable, composable control flow.

### 6. Configuration as Code

```python
@model_validator(mode="after")
def _check_api_key(self) -> VibeConfig:
    # Validate at construction time, not runtime
```

**Why**: Fail fast. Don't discover missing API keys mid-conversation.

### 7. Explicit Statistics

Every code path updates stats:
```python
self.stats.tool_calls_agreed += 1
# or
self.stats.tool_calls_rejected += 1
# or
self.stats.tool_calls_failed += 1
```

**Why**: Enables cost tracking, debugging, and analytics.

---

## File Reference

| File | Lines | Responsibility |
|------|-------|----------------|
| `agent.py` | 963 | Core orchestrator, conversation loop, tool execution |
| `config.py` | 564 | Configuration loading, validation, persistence |
| `system_prompt.py` | 422 | Dynamic system prompt construction |
| `tools/base.py` | 284 | Abstract base class for tools |
| `tools/manager.py` | 272 | Tool discovery, instantiation, lifecycle |
| `types.py` | 257 | Events, messages, statistics types |
| `interaction_logger.py` | 246 | Session persistence and recovery |
| `middleware.py` | 220 | Control flow middleware pipeline |
| `llm/backend/mistral.py` | 333 | Mistral API implementation |
| `llm/format.py` | 271 | Tool call parsing and formatting |
| `llm/types.py` | 121 | Backend protocol definition |
| `modes.py` | 109 | Agent mode configurations |
| `programmatic.py` | 66 | Public API entry point |

---

## Summary

Building a coding agent requires careful attention to:

1. **Extensibility** - Tools, providers, and middleware should be pluggable
2. **Safety** - Permission systems, allowlists/denylists, mode restrictions
3. **Observability** - Events, statistics, session logging
4. **Resilience** - Timeouts, error handling, graceful degradation
5. **Developer experience** - Type safety, configuration flexibility, clear abstractions

The Mistral Vibe core module demonstrates these principles through a well-structured codebase that balances flexibility with maintainability.

---

*This document was generated from analysis of the Mistral Vibe codebase. For the latest code, refer to the source files directly.*
