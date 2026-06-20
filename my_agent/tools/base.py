"""
tools/base.py - 工具基类与注册表

原理说明：
-----------
在 Agent 系统中，"工具"是 Agent 能力的扩展。
每个工具由 3 部分组成：

  1. 描述（Schema）：告诉 LLM "这个工具叫什么、能做什么、需要什么参数"
     → LLM 根据描述来决定是否调用、怎么调用

  2. 执行（Execute）：真正去做事情的代码
     → 读文件、执行命令、调 API 等

  3. 注册（Register）：让系统知道有哪些工具可用
     → 集中管理，方便获取所有工具的描述

设计模式：
  - BaseTool：抽象基类，定义工具的接口规范
  - ToolRegistry：工具注册表，管理所有已注册的工具
  - @register_tool：装饰器，类定义完自动注册

LLM 看到的工具描述格式（OpenAI Function Calling 标准）：
  {
    "type": "function",
    "function": {
      "name": "read_file",
      "description": "读取文件内容",
      "parameters": {
        "type": "object",
        "properties": {
          "path": {"type": "string", "description": "文件路径"}
        },
        "required": ["path"]
      }
    }
  }
"""


class BaseTool:
    """
    工具抽象基类。

    所有工具必须继承此类，并实现：
    - name: 工具名称（LLM 用这个名称来调用）
    - description: 工具描述（告诉 LLM 这个工具能做什么）
    - parameters: 参数的 JSON Schema（告诉 LLM 需要传什么参数）
    - execute(): 实际的执行逻辑

    示例:
        class MyTool(BaseTool):
            name = "my_tool"
            description = "做某件事"
            parameters = {
                "type": "object",
                "properties": {
                    "arg1": {"type": "string", "description": "参数说明"}
                },
                "required": ["arg1"]
            }

            def execute(self, arg1: str) -> str:
                return f"执行结果: {arg1}"
    """

    name: str = ""
    description: str = ""
    parameters: dict = {}

    def execute(self, **kwargs) -> str:
        """
        执行工具。

        参数:
            **kwargs: LLM 传来的参数（已解析为字典）
                      键名对应 parameters 中定义的属性名

        返回:
            str: 工具执行结果，会被作为 tool 消息发回给 LLM
        """
        raise NotImplementedError("工具必须实现 execute 方法")

    @classmethod
    def to_openai_schema(cls) -> dict:
        """
        将工具描述转换为 OpenAI Function Calling 要求的格式。

        原理:
            LLM API 要求工具描述遵循特定格式，
            这个方法把我们的工具类自动转换成那个格式，
            避免手写 JSON 出错。

        返回:
            dict: OpenAI 格式的工具描述
        """
        return {
            "type": "function",
            "function": {
                "name": cls.name,
                "description": cls.description,
                "parameters": cls.parameters,
            },
        }


class ToolRegistry:
    """
    工具注册表 - 集中管理所有可用工具。

    原理:
        Agent 需要知道"我有哪些工具可以用"，
        ToolRegistry 就是工具的花名册。

        它提供 3 个核心能力：
        1. register() - 注册新工具
        2. get_all_schemas() - 获取所有工具的描述（传给 LLM）
        3. execute() - 根据名称找到工具并执行

    设计说明:
        使用类变量（而非实例变量）存储工具，
        因为注册表是全局唯一的，不需要多个实例。
    """

    _tools: dict[str, type[BaseTool]] = {}

    @classmethod
    def register(cls, tool_class: type[BaseTool]):
        """
        注册一个工具类。

        参数:
            tool_class: 继承自 BaseTool 的工具类
        """
        if not tool_class.name:
            raise ValueError(f"工具 {tool_class.__name__} 未设置 name 属性")
        cls._tools[tool_class.name] = tool_class

    @classmethod
    def get_all_schemas(cls) -> list[dict]:
        """
        获取所有已注册工具的 OpenAI 格式描述。

        这些描述会作为 tools 参数传给 LLM，
        LLM 据此了解"我有哪些工具可以用"。

        返回:
            list[dict]: 所有工具的描述列表
        """
        return [tool.to_openai_schema() for tool in cls._tools.values()]

    @classmethod
    def execute(cls, name: str, arguments: dict) -> str:
        """
        根据工具名称执行工具。

        流程:
            1. 从注册表中找到工具类
            2. 实例化工具
            3. 调用 execute(**arguments)
            4. 返回结果

        参数:
            name: 工具名称（LLM 返回的 function name）
            arguments: 工具参数（LLM 返回的 arguments JSON 解析后的字典）

        返回:
            str: 工具执行结果

        异常:
            ValueError: 工具不存在
        """
        if name not in cls._tools:
            return f"错误: 工具 '{name}' 不存在。可用工具: {list(cls._tools.keys())}"

        tool_class = cls._tools[name]
        tool = tool_class()
        try:
            return tool.execute(**arguments)
        except Exception as e:
            # 工具执行出错时，把错误信息返回给 LLM
            # LLM 会根据错误信息调整策略（比如换参数重试）
            return f"工具执行出错: {type(e).__name__}: {e}"

    @classmethod
    def list_tools(cls) -> list[str]:
        """列出所有已注册的工具名称。"""
        return list(cls._tools.keys())


def register_tool(cls: type[BaseTool]) -> type[BaseTool]:
    """
    工具注册装饰器。

    用法:
        @register_tool
        class MyTool(BaseTool):
            name = "my_tool"
            ...

    原理:
        装饰器在类定义完成后立即执行，
        自动调用 ToolRegistry.register(cls) 完成注册。
        这样写工具时只需要加一个 @register_tool，
        不用手动注册。
    """
    ToolRegistry.register(cls)
    return cls
