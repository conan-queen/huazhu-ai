# 华住AI智能助手 - 模块包
from modules.rag import HotelRAG
from modules.tools import call_tool, TOOLS_REGISTRY
from modules.agent import HotelAgent, detect_intent, create_agent
from modules.chat_manager import ChatManager, create_chat_manager
from modules.clip_search import CLIPRoomSearch
from modules.voice import VoiceManager

__all__ = [
    "HotelRAG",
    "call_tool",
    "TOOLS_REGISTRY",
    "HotelAgent",
    "detect_intent",
    "create_agent",
    "ChatManager",
    "create_chat_manager",
    "CLIPRoomSearch",
    "VoiceManager",
]
