"""
main.py - 程序入口，最简对话原型

原理说明：
-----------
这是整个 Agent 系统的最小可用原型（MVP）。

工作流程：
  1. 定义 System Prompt —— 告诉 LLM "你是谁、该怎么表现"
  2. 进入循环，不断读取用户输入
  3. 将用户消息追加到对话历史
  4. 把完整对话历史发给 LLM，获取回复
  5. 将 AI 回复追加到对话历史（用于下一轮的上下文）
  6. 打印回复，回到步骤 2

注意：这个版本是最简单的，后续会在此基础上加入：
  - 工具调用（Function Calling）
  - 上下文窗口管理
  - Agent 循环（ReAct 模式）
"""

from my_agent.llm import chat_stream

# ===== System Prompt =====
# 这是 Agent 的"灵魂"——定义了 AI 的角色和行为规范
# 它会被放在每条请求的最前面，LLM 会据此调整自己的回复风格
SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "你是一个有帮助的 AI 编程助手。"
        "请用简洁清晰的中文回答用户的编程相关问题。"
        "如果不确定答案，请诚实说明而不是编造。"
    ),
}


def main():
    """
    主函数：实现最简对话循环。

    这个函数展示了一个 Agent 的核心交互模式：
    读取输入 → 构建消息 → 调用 LLM → 输出结果

    当前是最简版本，只有"用户 → AI"的单次往返，
    后续 Step 4 会加入完整的多轮对话历史管理。
    """
    print("=" * 50)
    print("  My Agent - 你的 AI 编程助手")
    print("  输入 'exit' 或 'quit' 退出")
    print("=" * 50)
    print()

    while True:
        # 1. 读取用户输入
        user_input = input("你: ").strip()

        # 跳过空输入
        if not user_input:
            continue

        # 检查退出命令
        if user_input.lower() in ("exit", "quit"):
            print("再见！")
            break

        # 2. 构建消息列表
        #    当前是最简版：只有 system prompt + 当前这条用户消息
        #    后续会维护完整的多轮对话历史
        messages = [
            SYSTEM_PROMPT,
            {"role": "user", "content": user_input},
        ]

        # 3. 流式调用 LLM
        #    使用 chat_stream 逐 token 打印，而不是等完整回复
        #    print(end="", flush=True) 确保每个 token 立刻显示在终端，不被缓冲
        try:
            print("\nAI: ", end="", flush=True)
            for token in chat_stream(messages):
                print(token, end="", flush=True)  # 逐字打印，不换行
            print("\n")  # 打完换行
        except Exception as e:
            print(f"\n调用失败: {e}\n")


if __name__ == "__main__":
    main()
