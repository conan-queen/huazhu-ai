"""
多轮对话管理器
功能：对话历史管理 + 用户偏好画像 + 意图追踪 + 对话摘要
"""
import json
from typing import List, Optional, Dict
from datetime import datetime


class UserProfile:
    """用户偏好画像，从对话中动态提取"""
    def __init__(self):
        self.preferred_city: Optional[str] = None
        self.preferred_brand: Optional[str] = None
        self.preferred_floor: Optional[str] = None  # high/low/None
        self.preferred_bed: Optional[str] = None    # king/twin/None
        self.budget_range: Optional[tuple] = None   # (min, max)
        self.purpose: Optional[str] = None          # business/leisure/family
        self.checkin_date: Optional[str] = None
        self.checkout_date: Optional[str] = None
        self.special_requests: List[str] = []       # 宠物/儿童/无障碍等

    def update_from_message(self, message: str):
        """从用户消息中提取并更新偏好"""
        msg = message.lower()

        # 城市
        for city in ["上海", "北京", "广州", "深圳", "杭州", "成都", "南京", "西安", "武汉", "重庆", "苏州"]:
            if city in message:
                self.preferred_city = city

        # 品牌
        for brand in ["全季", "汉庭", "桔子", "漫心", "CitiGo"]:
            if brand in message:
                self.preferred_brand = brand

        # 楼层偏好
        if any(kw in message for kw in ["高楼层", "高层", "视野好", "景观好"]):
            self.preferred_floor = "high"
        elif any(kw in message for kw in ["低楼层", "低层", "方便走动"]):
            self.preferred_floor = "low"

        # 出行目的
        if any(kw in message for kw in ["出差", "商务", "开会", "工作"]):
            self.purpose = "business"
        elif any(kw in message for kw in ["旅游", "度假", "玩", "观光"]):
            self.purpose = "leisure"
        elif any(kw in message for kw in ["全家", "孩子", "家庭", "亲子"]):
            self.purpose = "family"

        # 预算
        import re
        budget_match = re.search(r"(\d+)(元|块|以内|以下|左右)", message)
        if budget_match:
            budget = int(budget_match.group(1))
            self.budget_range = (0, budget)

        # 特殊需求
        special_kws = {
            "宠物": "宠物友好",
            "婴儿": "婴儿设施",
            "儿童": "儿童友好",
            "无障碍": "无障碍设施",
            "禁烟": "禁烟房",
            "安静": "安静房间"
        }
        for kw, tag in special_kws.items():
            if kw in message and tag not in self.special_requests:
                self.special_requests.append(tag)

    def to_context_str(self) -> str:
        """输出用户画像摘要，注入Prompt"""
        parts = []
        if self.preferred_city:
            parts.append(f"目标城市：{self.preferred_city}")
        if self.preferred_brand:
            parts.append(f"偏好品牌：{self.preferred_brand}")
        if self.preferred_floor == "high":
            parts.append("偏好高楼层")
        if self.budget_range:
            parts.append(f"预算上限：{self.budget_range[1]}元/晚")
        if self.purpose:
            purpose_map = {"business": "商务出差", "leisure": "旅游度假", "family": "家庭出行"}
            parts.append(f"出行目的：{purpose_map.get(self.purpose, self.purpose)}")
        if self.special_requests:
            parts.append(f"特殊需求：{', '.join(self.special_requests)}")
        return "、".join(parts) if parts else ""

    def to_dict(self) -> dict:
        return {
            "preferred_city": self.preferred_city,
            "preferred_brand": self.preferred_brand,
            "preferred_floor": self.preferred_floor,
            "budget_range": self.budget_range,
            "purpose": self.purpose,
            "special_requests": self.special_requests,
        }


class ChatManager:
    def __init__(self, max_history_turns: int = 10):
        """
        Args:
            max_history_turns: 保留的最大对话轮次（防止context过长）
        """
        self.max_history_turns = max_history_turns
        self.history: List[Dict] = []       # [{"role": "user/assistant", "content": "...", "timestamp": "..."}]
        self.user_profile = UserProfile()
        self.session_start = datetime.now().isoformat()
        self.tool_calls_log: List[dict] = []  # 记录所有工具调用

    def add_user_message(self, content: str):
        """添加用户消息，同时更新用户画像"""
        self.user_profile.update_from_message(content)
        self.history.append({
            "role": "user",
            "content": content,
            "timestamp": datetime.now().isoformat()
        })

    def add_assistant_message(self, content: str, tool_calls: list = None):
        """添加AI回复"""
        self.history.append({
            "role": "assistant",
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
        if tool_calls:
            self.tool_calls_log.extend(tool_calls)

    def get_messages_for_llm(self) -> List[Dict]:
        """
        获取用于LLM推理的消息列表
        超出max_history_turns时保留最近的对话
        """
        # 保留最近N轮（每轮含user+assistant共2条）
        max_msgs = self.max_history_turns * 2
        recent = self.history[-max_msgs:] if len(self.history) > max_msgs else self.history
        
        # 只返回role和content，过滤掉timestamp等
        return [{"role": m["role"], "content": m["content"]} for m in recent]

    def get_profile_context(self) -> str:
        """获取用户画像上下文，注入Prompt"""
        return self.user_profile.to_context_str()

    def clear(self):
        """清空对话历史（新会话）"""
        self.history = []
        self.user_profile = UserProfile()
        self.tool_calls_log = []
        self.session_start = datetime.now().isoformat()

    def get_gradio_history(self) -> List[List]:
        """转换为Gradio Chatbot格式：[[user_msg, ai_msg], ...]"""
        gradio_history = []
        i = 0
        while i < len(self.history):
            if self.history[i]["role"] == "user":
                user_msg = self.history[i]["content"]
                ai_msg = None
                if i + 1 < len(self.history) and self.history[i + 1]["role"] == "assistant":
                    ai_msg = self.history[i + 1]["content"]
                    i += 2
                else:
                    i += 1
                gradio_history.append([user_msg, ai_msg])
            else:
                i += 1
        return gradio_history

    def export_session(self) -> str:
        """导出完整对话记录（JSON格式）"""
        session_data = {
            "session_start": self.session_start,
            "session_end": datetime.now().isoformat(),
            "user_profile": self.user_profile.to_dict(),
            "history": self.history,
            "tool_calls": self.tool_calls_log,
            "total_turns": len([m for m in self.history if m["role"] == "user"])
        }
        return json.dumps(session_data, ensure_ascii=False, indent=2)


# ---- 全局对话管理器（Gradio无状态，通过gr.State管理） ----
def create_chat_manager() -> ChatManager:
    return ChatManager(max_history_turns=10)


if __name__ == "__main__":
    # 测试对话管理
    manager = ChatManager()
    
    test_msgs = [
        "我下周五要去上海出差，想订全季酒店",
        "要高楼层安静的，预算400元以内",
        "有没有宠物友好的房间？",
    ]
    
    for msg in test_msgs:
        manager.add_user_message(msg)
        manager.add_assistant_message(f"收到您的需求：{msg}，正在为您查询...")
    
    print("用户画像:", manager.user_profile.to_dict())
    print("画像描述:", manager.get_profile_context())
    print("LLM消息条数:", len(manager.get_messages_for_llm()))
