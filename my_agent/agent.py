"""
agent.py - Agent 循环核心（整个项目最重要的文件）

原理说明：
-----------
Agent 的核心是一个 "思考-行动-观察" 的循环，学术上叫 ReAct 模式：

  ReAct = Reasoning（推理） + Acting（行动）

  1. Reasoning: 把对话历史 + 工具描述发给 LLM
  2. LLM 判断:
     - 不需要工具 → 直接文本回复 → 循环结束
     - 需要工具 → 返回 tool_calls（调用请求）
  3. Acting: 我们的代码执行工具，得到结果
  4. Observing: 把工具结果加回对话历史
  5. 回到步骤 1，让 LLM 根据工具结果继续推理

  这个循环可能重复多次（LLM 可能需要连续调用多个工具），
  直到 LLM 不再调用工具，给出最终文本回复。

  这就是 Qoder 等 AI Agent 的"心脏"——一切复杂任务的执行都依赖这个循环。

消息角色：
  - system: 系统指令（Agent 的行为规范）
  - user: 用户消息
  - assistant: AI 回复（可以是文本，也可以是 tool_calls）
  - tool: 工具执行结果（带 tool_call_id 关联到具体的调用）
"""

import json
from my_agent.llm import chat_with_tools
from my_agent.tools.base import ToolRegistry

# 最大工具调用轮次，防止无限循环
# （比如 LLM 反复调用同一个工具却得不到满意结果）
MAX_TOOL_ROUNDS = 10

# ===== System Prompt =====
# Agent 的行为规范，告诉 LLM 它是什么角色、有什么工具、该怎么表现
SYSTEM_PROMPT = {
    "role": "system",
    "content": (
        "你是一个有帮助的 AI 编程助手。"
        "请用简洁清晰的中文回答用户的问题。"
        "你有工具可以使用，当用户的请求需要用到工具时，请主动调用。"
        "如果不确定答案，请诚实说明而不是编造。"
    ),
}


def run(user_input: str, history: list[dict]):
    """
    Agent 主循环：处理一条用户输入，可能涉及多轮工具调用。

    参数:
        user_input: 用户输入的文本
        history: 对话历史列表（会被原地修改，用于维护多轮上下文）

    流程:
        用户输入 → LLM 推理 → [工具调用 → 执行 → 结果回传 → LLM 再推理] → 最终回复
    """
    # 1. 把用户消息加入历史
    history.append({"role": "user", "content": user_input})

    # 2. 获取所有可用工具的描述
    tools = ToolRegistry.get_all_schemas()

    # 3. 构建完整的消息列表（system prompt + 对话历史）
    messages = [SYSTEM_PROMPT] + history

    # 4. Agent 循环：反复调用 LLM 直到得到文本回复（而非工具调用）
    for round_num in range(1, MAX_TOOL_ROUNDS + 1):

        # --- 调试日志：每次 LLM 调用前 ---
        print(f"  [LLM调用] 第{round_num}轮 | 消息数: {len(messages)} | 工具数: {len(tools)}")

        # 调用 LLM（带工具描述）
        response = chat_with_tools(messages, tools)
        message = response.choices[0].message

        # --- 调试日志：token 消耗 ---
        usage = response.usage
        if usage:
            print(f"  [Token] prompt: {usage.prompt_tokens} | completion: {usage.completion_tokens} | total: {usage.total_tokens}")

        # ----- 判断分支 -----

        # 情况 A: LLM 返回普通文本 → 任务完成
        if not message.tool_calls:
            print(f"  [结果] 普通文本回复（未触发工具）")
            # 把 AI 回复加入历史（用于后续多轮对话）
            history.append({
                "role": "assistant",
                "content": message.content,
            })
            # 直接输出已经生成的回复
            # 注意：这次没有用流式输出，因为内容已经在第一次 chat_with_tools 中获取了
            # 如果需要流式效果，可以用 stream + tools 的混合模式（较复杂，后续优化）
            print(f"AI: {message.content}\n")
            return

        # 情况 B: LLM 要调用工具
        tool_names = [tc.function.name for tc in message.tool_calls]
        print(f"  [思考] 决定调用工具: {', '.join(tool_names)}")

        # B1: 把 AI 的调用请求（assistant 消息）加入历史
        #     注意：需要包含 tool_calls 信息，这样后续 tool 消息才能关联上
        history.append({
            "role": "assistant",
            "content": message.content,  # 可能为 None
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ],
        })

        # B2: 逐个执行工具
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            # LLM 返回的 arguments 是 JSON 字符串，需要解析为字典
            try:
                arguments = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                arguments = {}

            print(f"  [行动] 执行工具 {name}({arguments})")

            # 真正执行工具！LLM 说要用什么工具，我们的代码来执行
            result = ToolRegistry.execute(name, arguments)

            print(f"  [观察] 工具返回: {result[:100]}{'...' if len(result) > 100 else ''}")

            # B3: 把工具结果作为 tool 消息加入历史
            #     tool_call_id 让 LLM 知道这个结果对应哪个调用
            history.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        # B4: 更新 messages，准备下一轮循环
        messages = [SYSTEM_PROMPT] + history

    # 超过最大轮次，强制结束
    print("AI: (工具调用轮次已达上限，强制结束)\n")
