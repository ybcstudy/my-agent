"""
main.py - 程序入口

原理说明：
-----------
这是整个 Agent 系统的入口，负责：
  1. 初始化工具系统（import tools 包触发自动注册）
  2. 维护对话历史（跨多轮对话）
  3. REPL 交互循环（Read-Eval-Print Loop）

工作流程：
  用户输入 → agent.run() → [可能多轮工具调用] → 流式输出最终回复 → 等待下一条输入
"""

# 导入 tools 包，触发所有工具的自动注册
# 这是 Python 的一个常用技巧：import 模块会执行其顶层代码，
# @register_tool 装饰器在此时完成注册
import my_agent.tools  # noqa: F401

from my_agent.agent import run
from my_agent.tools.base import ToolRegistry


def main():
    """
    主函数：REPL 交互循环。

    REPL = Read-Eval-Print Loop（读取-求值-输出-循环）
    这是 CLI 程序最经典的交互模式。
    """
    # 打印欢迎信息 + 可用工具列表
    print("=" * 50)
    print("  My Agent - 你的 AI 编程助手")
    print("  输入 'exit' 或 'quit' 退出")
    print(f"  可用工具: {', '.join(ToolRegistry.list_tools())}")
    print("=" * 50)
    print()

    # 对话历史：跨多轮对话维护，让 AI 能"记住"之前的对话
    # 后续 Step 4 会加入上下文窗口管理（token 计数、超长截断）
    history = []

    while True:
        # 读取用户输入
        user_input = input("你: ").strip()

        # 跳过空输入
        if not user_input:
            continue

        # 检查退出命令
        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        # 交给 Agent 处理（可能涉及多轮工具调用）
        try:
            run(user_input, history)
        except Exception as e:
            print(f"\n出错: {e}\n")


if __name__ == "__main__":
    main()
