"""
Agent 调度层 - ReAct范式实现
流程：用户输入 → 意图识别 → 工具选择 → 工具执行 → RAG检索 → LLM生成回复
"""
import re
import json
from typing import List, Tuple, Optional, Generator

from modules.tools import call_tool, TOOLS_REGISTRY
from modules.rag import HotelRAG


# ============================================================
# 意图识别（规则 + 关键词，快速判断）
# ============================================================
INTENT_RULES = {
    "query_price": {
        "keywords": ["房价", "价格", "多少钱", "费用", "订房", "预订", "几折", "优惠", "会员价"],
        "tools": ["search_room_price"]
    },
    "query_weather": {
        "keywords": ["天气", "气温", "下雨", "晴", "温度", "穿什么", "带伞", "几度"],
        "tools": ["get_weather"]
    },
    "query_poi": {
        "keywords": ["地铁", "交通", "怎么去", "附近", "周边", "景点", "餐厅", "机场", "高铁", "怎么走"],
        "tools": ["search_nearby_poi"]
    },
    "query_policy": {
        "keywords": ["入住", "退房", "时间", "押金", "早餐", "发票", "宠物", "儿童", "加床", "退改", "政策"],
        "tools": []  # 纯RAG检索
    },
    "query_member": {
        "keywords": ["会员", "积分", "H Rewards", "华住会", "升级", "权益", "免费"],
        "tools": []
    },
    "image_search": {
        "keywords": ["这种风格", "这张图", "这个房间", "以图", "图片", "照片", "找相似"],
        "tools": []  # 由外部CLIP模块处理
    }
}

def detect_intent(user_message: str) -> Tuple[str, List[str]]:
    """
    识别用户意图，返回(意图类型, 需要调用的工具列表)
    一条消息可能触发多个意图
    """
    triggered_tools = []
    triggered_intents = []

    for intent, config in INTENT_RULES.items():
        if any(kw in user_message for kw in config["keywords"]):
            triggered_intents.append(intent)
            triggered_tools.extend(config["tools"])

    # 去重保持顺序
    triggered_tools = list(dict.fromkeys(triggered_tools))

    if not triggered_intents:
        triggered_intents = ["general_qa"]

    return triggered_intents, triggered_tools


def extract_params_from_message(user_message: str, tool_name: str) -> dict:
    """
    从用户消息中提取工具调用参数（简单规则提取）
    生产环境可替换为LLM参数提取
    """
    params = {}

    if tool_name == "search_room_price":
        # 品牌识别
        for brand in ["全季", "汉庭", "桔子", "漫心"]:
            if brand in user_message:
                params["brand"] = brand
                break
        if "brand" not in params:
            params["brand"] = "全季"  # 默认

        # 城市识别（简单版）
        cities = ["上海", "北京", "广州", "深圳", "杭州", "成都", "南京", "西安", "武汉", "重庆"]
        for city in cities:
            if city in user_message:
                params["city"] = city
                break
        if "city" not in params:
            params["city"] = "上海"

        # 偏好识别
        params["prefer_high_floor"] = any(kw in user_message for kw in ["高楼层", "高层", "楼层高", "视野"])
        params["prefer_quiet"] = any(kw in user_message for kw in ["安静", "隔音", "不吵", "朝南"])

        # 日期识别（简化，实际可用dateparser库）
        import re
        date_match = re.search(r"(\d{4}-\d{2}-\d{2}|\d+月\d+日|下周[一二三四五六日天])", user_message)
        if date_match:
            params["checkin"] = date_match.group(0)

    elif tool_name == "get_weather":
        cities = ["上海", "北京", "广州", "深圳", "杭州", "成都", "南京", "西安", "武汉", "重庆"]
        for city in cities:
            if city in user_message:
                params["city"] = city
                break
        if "city" not in params:
            params["city"] = "上海"

    elif tool_name == "search_nearby_poi":
        # 确定酒店位置（从上下文中提取，这里简化处理）
        params["hotel_address"] = "上海南京西路"  # 实际应从对话历史中提取

        poi_map = {
            "地铁": ["地铁", "地铁站", "乘地铁"],
            "景点": ["景点", "游览", "参观", "旅游"],
            "餐饮": ["餐厅", "吃饭", "美食", "饭店"],
            "便利": ["便利店", "超市", "ATM", "取款"]
        }
        requested_types = []
        for poi_type, kws in poi_map.items():
            if any(kw in user_message for kw in kws):
                requested_types.append(poi_type)
        if not requested_types:
            requested_types = ["地铁", "景点"]
        params["poi_types"] = requested_types

    return params


# ============================================================
# 主Agent类
# ============================================================
class HotelAgent:
    def __init__(self, llm_pipeline, rag: HotelRAG, system_prompt: str = ""):
        """
        Args:
            llm_pipeline: HuggingFace pipeline 或自定义LLM推理函数
            rag: HotelRAG实例
            system_prompt: 系统提示词
        """
        self.llm = llm_pipeline
        self.rag = rag
        self.system_prompt = system_prompt

    def _call_llm(self, messages: list) -> str:
        """调用LLM生成回复"""
        try:
            # HuggingFace transformers pipeline
            if hasattr(self.llm, "__call__"):
                # 将messages转为文本
                prompt = self._messages_to_prompt(messages)
                output = self.llm(prompt, max_new_tokens=512, do_sample=True, temperature=0.7)
                if isinstance(output, list):
                    return output[0].get("generated_text", "").replace(prompt, "").strip()
                return str(output)
        except Exception as e:
            return f"[LLM调用错误: {e}]"

    def _messages_to_prompt(self, messages: list) -> str:
        """将对话历史转为Qwen格式的prompt"""
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<|im_start|>system\n{content}<|im_end|>")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>")
            elif role == "assistant":
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def run(
        self,
        user_message: str,
        chat_history: list = None,
        image_search_result: str = None
    ) -> Tuple[str, list]:
        """
        Agent主入口
        
        Args:
            user_message: 用户当前输入
            chat_history: 历史对话 [{"role": "user/assistant", "content": "..."}]
            image_search_result: CLIP图片搜索结果（如有）
        
        Returns:
            (ai_reply, tool_calls_log)
        """
        if chat_history is None:
            chat_history = []

        tool_calls_log = []

        # Step 1: 意图识别
        intents, tools_to_call = detect_intent(user_message)

        # Step 2: Tool Calling
        tool_results = {}
        for tool_name in tools_to_call:
            params = extract_params_from_message(user_message, tool_name)
            print(f"[Agent] 调用工具: {tool_name}, 参数: {params}")
            result = call_tool(tool_name, **params)
            tool_results[tool_name] = result
            tool_calls_log.append({
                "tool": tool_name,
                "params": params,
                "result": result.get("result", result)
            })

        # Step 3: RAG检索
        rag_results = self.rag.retrieve(user_message, top_k=4)
        rag_context = self.rag.format_context(rag_results)

        # Step 4: 构建最终Prompt
        context_parts = []
        if tool_results:
            context_parts.append("【实时查询结果】")
            for tool_name, result in tool_results.items():
                context_parts.append(f"{tool_name}: {json.dumps(result.get('result', {}), ensure_ascii=False)}")

        if image_search_result:
            context_parts.append(f"【图片搜索结果】\n{image_search_result}")

        context_parts.append(f"【知识库参考信息】\n{rag_context}")
        context = "\n\n".join(context_parts)

        # 构建messages
        messages = [{"role": "system", "content": self.system_prompt}]
        
        # 加入历史（最多保留最近5轮，防止context过长）
        recent_history = chat_history[-10:]  # 最近5轮（每轮2条）
        messages.extend(recent_history)

        # 当前用户消息（注入上下文）
        user_content = f"{user_message}\n\n{context}" if context else user_message
        messages.append({"role": "user", "content": user_content})

        # Step 5: LLM生成
        ai_reply = self._call_llm(messages)

        # 添加来源标注
        if rag_results:
            sources = list(set([src for _, _, src in rag_results]))
            source_str = "、".join(sources)
            # 不直接拼接，让前端处理来源展示
            tool_calls_log.append({"sources": sources})

        return ai_reply, tool_calls_log

    def run_stream(self, user_message: str, chat_history: list = None) -> Generator:
        """流式输出版本（用于Gradio streaming）"""
        reply, tool_log = self.run(user_message, chat_history)
        # 模拟流式：逐字输出
        buffer = ""
        for char in reply:
            buffer += char
            yield buffer, tool_log


# ============================================================
# 工厂函数：初始化完整的Agent
# ============================================================
def create_agent(config=None) -> HotelAgent:
    """
    根据配置初始化Agent，包含LLM加载和RAG加载
    """
    if config is None:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        import config as cfg
        config = cfg

    # 加载RAG
    rag = HotelRAG(
        embedding_model_path=config.EMBEDDING_MODEL_PATH,
        faiss_index_path=config.FAISS_INDEX_PATH
    )
    try:
        rag.load_index()
    except FileNotFoundError:
        print("[Agent] RAG索引不存在，请先运行: python modules/rag.py --build")
        print("[Agent] 将使用空知识库继续运行...")

    # 加载LLM
    print(f"[Agent] 加载LLM: {config.LLM_MODEL_PATH}")
    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        import torch

        tokenizer = AutoTokenizer.from_pretrained(
            config.LLM_MODEL_PATH,
            trust_remote_code=True
        )
        model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL_PATH,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True
        )
        llm_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=config.MAX_NEW_TOKENS,
            temperature=config.TEMPERATURE,
            top_p=config.TOP_P,
            repetition_penalty=config.REPETITION_PENALTY,
        )
    except Exception as e:
        print(f"[Agent] LLM加载失败: {e}")
        print("[Agent] 使用Mock LLM（仅用于测试）")
        def llm_pipeline(prompt, **kwargs):
            return [{"generated_text": prompt + "您好！我是华住AI助手，正在为您查询相关信息，请稍候。"}]

    return HotelAgent(
        llm_pipeline=llm_pipeline,
        rag=rag,
        system_prompt=config.SYSTEM_PROMPT
    )


if __name__ == "__main__":
    # 简单测试意图识别
    test_cases = [
        "我想订全季酒店，要高楼层，下周五入住",
        "上海天气怎么样，要不要带伞",
        "酒店附近有没有地铁站",
        "早餐几点开始？押金是多少？",
        "我是华住会员，有什么优惠",
    ]
    for msg in test_cases:
        intents, tools = detect_intent(msg)
        print(f"消息: {msg}")
        print(f"意图: {intents} | 工具: {tools}\n")
