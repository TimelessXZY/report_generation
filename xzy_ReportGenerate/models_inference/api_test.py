import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from modules.runtime_secrets import get_api_key
from openai import OpenAI

# 初始化客户端
client = OpenAI(
    base_url="https://yunwu.ai/v1",
    api_key=get_api_key("demo"),
    timeout=120
)

# 创建聊天完成
response = client.chat.completions.create(
  model="gpt-4o-2024-05-13",
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "请帮我写一段Python代码，实现两个数相加的功能。"},
  ]
)
print(response.choices[0].message.content)