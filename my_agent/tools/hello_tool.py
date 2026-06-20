"""
tools/hello_tool.py - 示例工具：打招呼

这是一个最简单的工具实现，用于验证 Function Calling 的完整流程：
  1. LLM 识别到需要调用工具
  2. 返回 tool_calls 结构化数据
  3. 我们的代码执行工具
  4. 结果喂回 LLM 生成最终回复

后续在 Step 3 中，会在这个框架下实现真正有用的工具（文件读写、Shell 命令等）。
"""

from my_agent.tools.base import BaseTool, register_tool


@register_tool
class HelloTool(BaseTool):
    """
    向指定的人打招呼的工具。

    这个工具本身没有实际价值，但它完整演示了：
    - 如何定义工具的 name/description/parameters
    - 如何实现 execute 方法
    - 如何通过 @register_tool 自动注册

    LLM 会看到的描述:
      "向指定的人打招呼，需要传入人名"
      参数: name (string) - 人名
    """

    name = "say_hello"
    description = "向指定的人打招呼"
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "要打招呼的人的名字",
            },
        },
        "required": ["name"],
    }

    def execute(self, name: str) -> str:
        """
        执行打招呼。

        参数:
            name: 人名（由 LLM 从用户消息中提取并传入）

        返回:
            str: 打招呼的结果文本
        """
        return f"已成功向 {name} 打招呼！你好呀, {name}!"
