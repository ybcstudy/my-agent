# Step 2: 工具系统（Function Calling）

## 目标

让 AI 从"只会说话"变成"能动手做事"。实现工具系统，使 LLM 能够自主决定何时调用工具、调用哪个工具、传什么参数，并根据工具返回的结果继续推理。

## 底层原理

### Function Calling 是什么？

普通对话中，LLM 只能生成文本回复。但通过 Function Calling 机制，我们可以告诉 LLM：
"你有一组工具可以用，如果需要就告诉我"。

LLM 在推理时如果发现需要用工具，**不会直接执行**（它没有执行能力），而是返回一个结构化的"调用请求"：

```
用户: "帮我看看 config.py 文件里有什么"

LLM 的思考过程:
  → 用户想看文件内容，我自己读不了文件
  → 但我有一个 read_file 工具
  → 我应该调用它，参数是 path="config.py"

LLM 返回的不是文本，而是一个工具调用请求:
{
  "role": "assistant",
  "tool_calls": [{
    "id": "call_abc123",
    "type": "function",
    "function": {
      "name": "read_file",
      "arguments": "{\"path\": \"config.py\"}"
    }
  }]
}
```

然后**我们的代码**负责：
1. 解析这个调用请求
2. 真正去读取 config.py 文件
3. 把文件内容作为 tool 角色的消息加回对话历史
4. 再次调用 LLM，让它根据文件内容生成最终回复

### 完整流程图

```
用户: "帮我看看 config.py 里有什么"
         │
         ▼
┌─────────────────────┐
│  调用 LLM           │  ← 带 tools 描述 + 对话历史
│  (第 1 次)          │
└─────────┬───────────┘
          │
          ▼ LLM 返回 tool_calls（不是文本！）
          │
┌─────────────────────┐
│  解析调用请求       │  → name: read_file
│  执行工具           │  → 真正读取 config.py
│  得到工具结果       │  → 结果: "DEBUG=True\n..."
└─────────┬───────────┘
          │
          ▼ 把工具结果加回对话历史
          │
┌─────────────────────┐
│  调用 LLM           │  ← 再次调用，这次带上了工具结果
│  (第 2 次)          │
└─────────┬───────────┘
          │
          ▼ LLM 这次返回普通文本
          │
    AI: "config.py 里有以下内容：..."
```

**核心要点**：LLM 自己不执行任何操作，它只是"说"要调用什么工具。真正的执行由我们的代码完成。这就是 Agent 的本质——**LLM 做大脑做决策，代码做手脚执行**。

### 工具描述格式（JSON Schema）

我们需要用 JSON Schema 告诉 LLM 每个工具的名称、描述、参数：

```json
{
  "type": "function",
  "function": {
    "name": "read_file",
    "description": "读取指定路径的文件内容",
    "parameters": {
      "type": "object",
      "properties": {
        "path": {
          "type": "string",
          "description": "文件的绝对或相对路径"
        }
      },
      "required": ["path"]
    }
  }
}
```

LLM 会根据 `description` 理解工具用途，根据 `parameters` 知道该传什么参数。

## 本步骤要做的事

### 1. 工具基类与注册机制 (`my_agent/tools/base.py`)

**职责**: 定义工具的抽象接口，提供工具注册和描述生成。

设计思路：
- 每个工具是一个类，继承自 `BaseTool`
- 类上声明 name、description、parameters（JSON Schema）
- 提供 `execute(**kwargs)` 方法执行具体逻辑
- 提供 `to_openai_schema()` 类方法，自动生成 OpenAI 要求的工具描述格式
- 用 `ToolRegistry` 单例管理所有已注册的工具

```python
# 伪代码，展示核心设计
class BaseTool:
    name: str           # 工具名，如 "read_file"
    description: str    # 描述，如 "读取指定文件的内容"
    parameters: dict    # JSON Schema，描述参数结构

    def execute(self, **kwargs) -> str:
        """执行工具，返回结果字符串"""
        raise NotImplementedError

    @classmethod
    def to_openai_schema(cls) -> dict:
        """转换为 OpenAI Function Calling 要求的格式"""
        return {
            "type": "function",
            "function": {
                "name": cls.name,
                "description": cls.description,
                "parameters": cls.parameters,
            }
        }


class ToolRegistry:
    """工具注册表 - 管理所有可用工具"""
    _tools = {}

    @classmethod
    def register(cls, tool_class):
        cls._tools[tool_class.name] = tool_class

    @classmethod
    def get_all_schemas(cls) -> list[dict]:
        """获取所有工具的 OpenAI 格式描述"""
        return [t.to_openai_schema() for t in cls._tools.values()]

    @classmethod
    def execute(cls, name: str, arguments: dict) -> str:
        """根据名称找到工具并执行"""
        tool = cls._tools[name]()
        return tool.execute(**arguments)
```

### 2. 实现一个示例工具 (`my_agent/tools/hello_tool.py`)

**职责**: Step 2 先实现一个最简单的工具来验证 Function Calling 流程跑通。

```python
# 伪代码
@register_tool
class HelloTool(BaseTool):
    name = "say_hello"
    description = "向指定的人打招呼"
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "人名"}
        },
        "required": ["name"]
    }

    def execute(self, name: str) -> str:
        return f"你好, {name}! 👋"
```

### 3. 改造 `llm.py` — 支持带工具的调用

**改动**: `chat` 和 `chat_stream` 函数新增 `tools` 参数。

```python
# 伪代码
def chat(messages, model=None, tools=None) -> ChatCompletion:
    """
    改动要点:
    - 新增 tools 参数（工具描述列表）
    - 返回完整的 response 对象（不是 str），
      因为调用方需要检查是否有 tool_calls
    """
    kwargs = {"model": model, "messages": messages}
    if tools:
        kwargs["tools"] = tools
    return client.chat.completions.create(**kwargs)
```

### 4. 新建 `agent.py` — Agent 循环核心

**职责**: 实现完整的 Agent Loop，串联 LLM 调用 + 工具执行。

这是整个项目的核心文件，实现了 Agent 的"思考-行动-观察"循环：

```python
# 伪代码，展示核心循环
def run(user_input: str, history: list[dict]):
    # 把用户消息加入历史
    history.append({"role": "user", "content": user_input})

    # 获取所有工具描述
    tools = ToolRegistry.get_all_schemas()

    while True:
        # 调用 LLM（带工具描述）
        response = chat(history, tools=tools)
        message = response.choices[0].message

        # 情况 1: LLM 返回普通文本 → 任务完成，退出循环
        if not message.tool_calls:
            print(message.content)
            history.append(message)
            break

        # 情况 2: LLM 返回工具调用 → 执行工具
        # 先把 AI 的调用请求加入历史
        history.append(message)

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)

            # 真正执行工具
            result = ToolRegistry.execute(name, args)

            # 把工具结果加入历史（role="tool"）
            history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        # 不 break，回到循环顶部，让 LLM 根据工具结果继续推理
```

### 5. 改造 `main.py` — 使用 Agent 循环

**改动**: 用 `agent.run()` 替换直接调用 `chat_stream()`。

## 文件清单

| 文件 | 操作 | 说明 |
|------|------|------|
| `my_agent/tools/__init__.py` | 新建 | 工具包标识，自动注册所有工具 |
| `my_agent/tools/base.py` | 新建 | 工具基类 BaseTool + 工具注册表 ToolRegistry |
| `my_agent/tools/hello_tool.py` | 新建 | 示例工具，验证流程用 |
| `my_agent/llm.py` | 修改 | chat/chat_stream 支持 tools 参数，返回完整 response |
| `my_agent/agent.py` | 新建 | Agent 循环核心，串联 LLM + 工具执行 |
| `my_agent/main.py` | 修改 | 改用 agent.run() 驱动对话 |

## 消息角色总结

到这一步，对话中会出现 4 种角色的消息：

| role | 说明 | 示例 |
|------|------|------|
| `system` | 系统指令 | "你是一个编程助手..." |
| `user` | 用户输入 | "帮我看看 config.py" |
| `assistant` | AI 回复（文本或工具调用） | 文本回复 或 `tool_calls: [...]` |
| `tool` | 工具执行结果 | `content: "文件内容..."` + `tool_call_id` |

## 验证标准

- [ ] 运行 `python -m my_agent.main`，输入"向小明打个招呼"
- [ ] Agent 自动识别需要调用 `say_hello` 工具
- [ ] 工具执行后 Agent 根据结果生成自然语言回复
- [ ] 普通问题（如"什么是Python"）仍然直接文本回复，不触发工具
- [ ] Git 提交并推送
