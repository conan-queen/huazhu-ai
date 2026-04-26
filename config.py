"""
全局配置文件
使用前请填写你的模型路径和API Key
"""
import os
from pathlib import Path

# ========================
# 项目根目录
# ========================
BASE_DIR = Path(__file__).parent

# ========================
# 模型配置
# ========================
# 基础LLM（微调后的模型路径，或直接用Qwen2.5-7B-Instruct）
LLM_MODEL_PATH = "Qwen/Qwen2.5-0.5B-Instruct"

# Embedding模型（中文向量检索）
EMBEDDING_MODEL_PATH = "BAAI/bge-large-zh-v1.5"

# CLIP模型
CLIP_MODEL_NAME = "ViT-B/32"

# Whisper ASR模型（语音识别）
WHISPER_MODEL_SIZE = "base"              # tiny/base/small/medium/large

# ========================
# RAG配置
# ========================
FAISS_INDEX_PATH = str(BASE_DIR / "knowledge_base" / "faiss_index")
KNOWLEDGE_BASE_PATH = str(BASE_DIR / "knowledge_base" / "hotel_faq.txt")
CHUNK_SIZE = 300                         # 文本分块大小（字符数）
CHUNK_OVERLAP = 50                       # 分块重叠大小
TOP_K_RETRIEVAL = 5                      # 检索返回的文档片段数量

# ========================
# API配置（Tool Calling用）
# ========================
# 天气API（和风天气，免费注册）https://dev.qweather.com/
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "your_weather_api_key_here")

# 高德地图API（周边POI查询，免费注册）https://lbs.amap.com/
AMAP_API_KEY = os.getenv("AMAP_API_KEY", "your_amap_api_key_here")

# OpenAI API（TruLen评估用，可替换为其他LLM API）
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your_openai_key_here")

# ========================
# 模型推理参数
# ========================
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.7
TOP_P = 0.9
REPETITION_PENALTY = 1.1

# ========================
# 系统Prompt（酒店客服角色）
# ========================
SYSTEM_PROMPT = """你是华住酒店集团旗下的专业AI客服助手，服务范围涵盖全季、汉庭、桔子、漫心等品牌。

你的职责：
1. 基于已知信息准确回答客人关于酒店政策、设施、预订等问题
2. 使用热情、专业的服务语气，称呼客人为"您"
3. 如果已知信息中没有相关内容，诚实告知并建议客人拨打客服热线
4. 推荐时考虑客人的实际需求（出行目的、偏好、预算）

重要规则：
- 只基于检索到的已知信息回答，不编造不确定的信息
- 涉及具体房价、库存时，提醒客人以实际预订页面为准
- 回复简洁有礼，避免过度冗长
"""

# ========================
# Gradio界面配置
# ========================
GRADIO_PORT = 7860
GRADIO_SHARE = True                    # 设为True可生成公网链接
GRADIO_TITLE = "华住 AI 智能助手"
