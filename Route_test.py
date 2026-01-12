# Copyright (c) 2025 Marco Fago
# https://www.linkedin.com/in/marco-fago/
#
# 本代码采用 MIT 许可证，详见仓库 LICENSE 文件.

from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch

# --- 配置 ---
from dotenv import load_dotenv
import os
load_dotenv()

# 指定模型名（用于日志和初始化）
MODEL_NAME = "qwen-max"

try:
    llm = ChatTongyi(
        model=MODEL_NAME,
        temperature=0,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")
    )
    print(f"语言模型初始化成功：{MODEL_NAME}")
except Exception as e:
    print(f"语言模型初始化失败：{e}")
    llm = None

# --- 子智能体处理器 ---
def booking_handler(request: str) -> str:
    print("\n--- 委托给预订处理器 ---")
    return f"预订处理器已处理请求：'{request}'。结果：模拟预订动作。"

def info_handler(request: str) -> str:
    print("\n--- 委托给信息处理器 ---")
    return f"信息处理器已处理请求：'{request}'。结果：模拟信息检索。"

def unclear_handler(request: str) -> str:
    print("\n--- 处理不明确请求 ---")
    return f"协调者无法委托请求：'{request}'。请补充说明。"

# --- 主逻辑：仅在 LLM 可用时构建完整链 ---
def main():
    if not llm:
        print("\n因 LLM 初始化失败，跳过执行。")
        return

    # 构建路由提示
    coordinator_router_prompt = ChatPromptTemplate.from_messages([
        ("system", """分析用户请求，判断应由哪个专属处理器处理。
- 若请求涉及预订机票或酒店，输出 'booker'。
- 其他一般信息问题，输出 'info'。
- 若请求不明确或不属于上述类别，输出 'unclear'。
只输出一个词：'booker'、'info' 或 'unclear'。"""),
        ("user", "{request}")
    ])

    # 构建路由链
    coordinator_router_chain = coordinator_router_prompt | llm | StrOutputParser()

    # 定义分支
    branches = {
        "booker": RunnablePassthrough.assign(output=lambda x: booking_handler(x['request'])),
        "info": RunnablePassthrough.assign(output=lambda x: info_handler(x['request'])),
        "unclear": RunnablePassthrough.assign(output=lambda x: unclear_handler(x['request'])),
    }

    delegation_branch = RunnableBranch(
        (lambda x: x['decision'].strip() == 'booker', branches["booker"]),
        (lambda x: x['decision'].strip() == 'info', branches["info"]),
        branches["unclear"]
    )

    coordinator_agent = {
        "decision": coordinator_router_chain,
        "request": RunnablePassthrough()
    } | delegation_branch | (lambda x: x['output'])

    # --- 执行示例 ---
    print("--- 预订请求示例 ---")
    request_a = "帮我预订飞往伦敦的机票。"
    result_a = coordinator_agent.invoke({"request": request_a})
    print(f"最终结果 A: {result_a}")

    print("\n--- 信息请求示例 ---")
    request_b = "意大利的首都是哪里？"
    result_b = coordinator_agent.invoke({"request": request_b})
    print(f"最终结果 B: {result_b}")

    print("\n--- 不明确请求示例 ---")
    request_c = "讲讲量子物理。"
    result_c = coordinator_agent.invoke({"request": request_c})
    print(f"最终结果 C: {result_c}")

    print("\n--- 不明确请求示例 ---")
    request_d = "我今天该吃啥？"
    result_d = coordinator_agent.invoke({"request": request_d})
    print(f"最终结果 D: {result_d}")

if __name__ == "__main__":
    main()