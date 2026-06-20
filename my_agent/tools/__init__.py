"""
tools 包 - 工具系统

原理说明：
-----------
Python 中，import 一个模块时会执行模块中的所有顶层代码。
所以我们在这里 import 所有工具模块，触发 @register_tool 装饰器，
让所有工具在程序启动时自动注册到 ToolRegistry。

后续每新增一个工具文件，只需在这里加一行 import 即可。
"""

# 导入工具模块，触发自动注册
from my_agent.tools.hello_tool import HelloTool  # noqa: F401
