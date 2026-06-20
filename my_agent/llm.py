"""
llm.py - LLM 调用封装层

原理说明：
-----------
大语言模型（LLM）本质上是一个无状态的文本生成器。
我们通过 OpenAI SDK 发送一个 HTTP POST 请求到智谱 AI 的 API 端点，
请求体包含：
  - model: 指定使用哪个模型（这里用免费的 glm-4-flash）
  - messages: 完整的对话历史数组（因为 LLM 无状态，每次都要带全量历史）

API 返回一个 JSON 响应，其中 choices[0].message.content 就是 AI 生成的文本回复。

流式模式（Streaming）：
  设置 stream=True 后，API 不会等完整回复生成完才返回，
  而是每生成一个 token（一个字/词）就通过 SSE（Server-Sent Events）立刻推过来。
  客户端拿到一个迭代器，逐 token 读取并打印，形成"逐字打字"效果。
  这大幅提升用户体验——不用干等几秒才看到回复。

智谱 AI 的 API 格式兼容 OpenAI 标准，所以可以直接用 openai SDK，
只需要把 base_url 改成智谱的地址即可。

Function Calling（工具调用）：
  通过 tools 参数告诉 LLM "你有哪些工具可以用"。
  LLM 在推理时如果决定需要工具，会返回 tool_calls 而非普通文本。
  我们的代码负责执行工具，然后把结果喂回 LLM 继续推理。
  注意：带 tools 的调用不支持 stream，因为需要先检查是否有 tool_calls。
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
# 这样 API Key 不用硬编码在代码里，也不会被提交到 Git
load_dotenv()

# 创建 OpenAI 客户端，指向智谱 AI 的 API 端点
# 智谱 AI 兼容 OpenAI 接口格式，所以可以用同一个 SDK
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
)

# 默认模型名称，从环境变量读取，没配就用 glm-4-flash
DEFAULT_MODEL = os.getenv("MODEL_NAME", "glm-4-flash")


def chat(messages: list[dict], model: str = None) -> str:
    """
    调用 LLM 获取回复。

    参数:
        messages: 对话消息列表，每条消息是一个字典，格式为：
                  {"role": "system"|"user"|"assistant", "content": "消息内容"}

                  - system: 系统指令，定义 AI 的行为规范（只需设置一次）
                  - user: 用户发送的消息
                  - assistant: AI 之前的回复（用于维持上下文）

        model: 可选，指定模型名称，不传则使用 DEFAULT_MODEL

    返回:
        str: AI 生成的文本回复

    原理:
        1. 将消息列表发送给 LLM API
        2. LLM 根据所有历史消息进行推理，生成回复
        3. 返回 choices[0].message.content（第一条回复的文本内容）
    """
    model = model or DEFAULT_MODEL

    response = client.chat.completions.create(
        model=model,
        messages=messages,
    )

    # response 结构：
    # {
    #   "id": "xxx",
    #   "choices": [
    #     {
    #       "message": {
    #         "role": "assistant",
    #         "content": "这是AI的回复内容"
    #       },
    #       "finish_reason": "stop"
    #     }
    #   ],
    #   "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
    # }
    return response.choices[0].message.content


def chat_stream(messages: list[dict], model: str = None):
    """
    流式调用 LLM，逐 token 生成回复。

    原理:
        与 chat() 的区别在于 stream=True。
        普通模式：服务器生成完整回复 → 一次性返回 → 客户端等待
        流式模式：服务器每生成一个 token → 立刻推送 → 客户端实时打印

        技术上使用 SSE（Server-Sent Events）协议：
        服务器保持 HTTP 连接不关闭，持续推送数据块：
          data: {"choices":[{"delta":{"content":"你"}}]}
          data: {"choices":[{"delta":{"content":"好"}}]}
          data: {"choices":[{"delta":{"content":"！"}}]}
          data: [DONE]

    参数:
        messages: 同 chat()
        model: 同 chat()

    返回:
        生成器（Generator），每次 yield 一个文本片段（token）
        调用方用 for token in chat_stream(...) 逐块消费
    """
    model = model or DEFAULT_MODEL

    # stream=True 让 API 返回一个流式迭代器，而非完整响应
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        stream=True,
    )

    # 遍历流中的每个 chunk（数据块）
    for chunk in stream:
        # chunk.choices[0].delta 是本次新增的内容片段
        # 与完整响应的 message 不同，delta 只包含"增量"部分
        delta = chunk.choices[0].delta
        if delta.content:
            yield delta.content  # 逐块产出文本片段


def chat_with_tools(messages: list[dict], tools: list[dict], model: str = None):
    """
    带工具描述的 LLM 调用，用于 Agent 循环。

    原理:
        与普通 chat() 的区别：
        1. 多了 tools 参数 —— 告诉 LLM 有哪些工具可用
        2. 返回完整的 response 对象（不是 str）
           因为调用方需要检查 message.tool_calls 来判断 LLM 是否要调用工具
        3. 不使用 stream 模式
           因为必须先拿到完整响应，判断是"文本回复"还是"工具调用请求"

    参数:
        messages: 对话消息列表（同 chat）
        tools: 工具描述列表（OpenAI Function Calling 格式）
        model: 可选，模型名称

    返回:
        openai 的 ChatCompletion 响应对象
        调用方通过 response.choices[0].message 获取消息
        - message.content: 文本回复（可能为 None）
        - message.tool_calls: 工具调用列表（可能为 None）
    """
    model = model or DEFAULT_MODEL

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,  # 传入工具描述，LLM 据此决定是否调用工具
    )

    return response
