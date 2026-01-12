import os
from langchain_community.chat_models import ChatTongyi  # 👈 关键修改
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 加载 .env
from dotenv import load_dotenv
load_dotenv()

# 初始化 Qwen 模型（默认使用 qwen-max，可选 qwen-plus, qwen-turbo 等）
llm = ChatTongyi(
    model="qwen-max",        # 或 "qwen-plus", "qwen-turbo"
    temperature=0,
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY")  # 显式传入或自动读取环境变量
)

# 提示 1：信息提取
prompt_extract = ChatPromptTemplate.from_template(
    "请从以下文本中提取技术规格：\n\n{text_input}"
)

# 提示 2：转为 JSON
prompt_transform = ChatPromptTemplate.from_template(
    "请将以下技术规格转为 JSON 格式，包含 'cpu'、'memory' 和 'storage' 三个键：\n\n{specifications}"
)

# 构建链
extraction_chain = prompt_extract | llm | StrOutputParser()

full_chain = (
    {"specifications": extraction_chain}
    | prompt_transform
    | llm
    | StrOutputParser()
)

# 输入文本
input_text = "新款笔记本配备 3.5GHz 八核处理器、16GB 内存和 1TB NVMe SSD。"

# 执行
final_result = full_chain.invoke({"text_input": input_text})

print("\n--- 最终 JSON 输出 ---")
print(final_result)