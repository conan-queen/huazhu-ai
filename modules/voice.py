"""
语音交互模块
ASR（语音转文字）：Whisper / FunASR
TTS（文字转语音）：pyttsx3 / edge-tts
"""
import os
import io
import tempfile
import threading
from pathlib import Path
from typing import Optional, Tuple


# ============================================================
# ASR - 语音识别（Whisper）
# ============================================================
class WhisperASR:
    def __init__(self, model_size: str = "base"):
        """
        Args:
            model_size: tiny / base / small / medium / large
            base 模型推荐，平衡速度与准确率，约150MB
        """
        self.model_size = model_size
        self.model = None

    def _load_model(self):
        if self.model is None:
            try:
                import whisper
                print(f"[ASR] 加载Whisper模型: {self.model_size}")
                self.model = whisper.load_model(self.model_size)
                print(f"[ASR] Whisper加载成功")
            except ImportError:
                print("[ASR] 未安装whisper，请执行: pip install openai-whisper")
                raise

    def transcribe(self, audio_path: str, language: str = "zh") -> Tuple[str, float]:
        """
        语音转文字
        
        Args:
            audio_path: 音频文件路径（支持mp3/wav/m4a等）
            language: 语言代码（zh=中文，en=英文）
        
        Returns:
            (识别文本, 置信度)
        """
        self._load_model()
        try:
            result = self.model.transcribe(
                audio_path,
                language=language,
                task="transcribe",
                fp16=False,        # CPU推理设为False
                verbose=False
            )
            text = result["text"].strip()
            # Whisper不直接提供置信度，用片段平均作为估计
            segments = result.get("segments", [])
            avg_logprob = sum(s.get("avg_logprob", -1) for s in segments) / len(segments) if segments else -1
            confidence = min(1.0, max(0.0, (avg_logprob + 1) / 1))  # 简单归一化
            return text, confidence
        except Exception as e:
            print(f"[ASR] 识别失败: {e}")
            return "", 0.0

    def transcribe_bytes(self, audio_bytes: bytes, suffix: str = ".wav") -> str:
        """处理来自Gradio的音频字节"""
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name
        try:
            text, _ = self.transcribe(tmp_path)
            return text
        finally:
            os.unlink(tmp_path)


# ============================================================
# TTS - 文字转语音
# ============================================================
class HotelTTS:
    def __init__(self, engine: str = "pyttsx3"):
        """
        Args:
            engine: pyttsx3（本地，无需网络）/ edge_tts（微软在线，音质更好）
        """
        self.engine_name = engine
        self._engine = None

    def _ensure_engine(self):
        if self._engine is None and self.engine_name == "pyttsx3":
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                # 配置中文语音
                voices = self._engine.getProperty("voices")
                for voice in voices:
                    if "zh" in voice.id.lower() or "chinese" in voice.name.lower():
                        self._engine.setProperty("voice", voice.id)
                        break
                self._engine.setProperty("rate", 180)   # 语速（词/分钟）
                self._engine.setProperty("volume", 0.9)  # 音量
            except ImportError:
                print("[TTS] 未安装pyttsx3: pip install pyttsx3")
                raise

    def speak(self, text: str) -> Optional[str]:
        """
        文字转语音
        Returns: 临时音频文件路径（播放完成后可删除）
        """
        if self.engine_name == "pyttsx3":
            return self._speak_pyttsx3(text)
        elif self.engine_name == "edge_tts":
            return self._speak_edge_tts(text)
        else:
            print(f"[TTS] 不支持的引擎: {self.engine_name}")
            return None

    def _speak_pyttsx3(self, text: str) -> Optional[str]:
        """本地TTS，无需网络"""
        self._ensure_engine()
        try:
            tmp_path = tempfile.mktemp(suffix=".mp3")
            self._engine.save_to_file(text, tmp_path)
            self._engine.runAndWait()
            return tmp_path
        except Exception as e:
            print(f"[TTS] pyttsx3错误: {e}")
            return None

    def _speak_edge_tts(self, text: str) -> Optional[str]:
        """微软Edge TTS（需网络，音质更好）"""
        try:
            import asyncio
            import edge_tts

            async def _generate():
                communicate = edge_tts.Communicate(text, voice="zh-CN-XiaoxiaoNeural")
                tmp_path = tempfile.mktemp(suffix=".mp3")
                await communicate.save(tmp_path)
                return tmp_path

            loop = asyncio.new_event_loop()
            result = loop.run_until_complete(_generate())
            loop.close()
            return result
        except ImportError:
            print("[TTS] 未安装edge-tts: pip install edge-tts，自动切换到pyttsx3")
            self.engine_name = "pyttsx3"
            return self._speak_pyttsx3(text)
        except Exception as e:
            print(f"[TTS] edge_tts错误: {e}")
            return None


# ============================================================
# 语音交互管理器（整合ASR+TTS）
# ============================================================
class VoiceManager:
    def __init__(self, asr_model_size: str = "base", tts_engine: str = "pyttsx3"):
        self.asr = WhisperASR(model_size=asr_model_size)
        self.tts = HotelTTS(engine=tts_engine)
        print(f"[Voice] 初始化完成: ASR=Whisper-{asr_model_size}, TTS={tts_engine}")

    def process_voice_input(self, audio_path: str) -> dict:
        """
        处理语音输入
        Returns:
            {
                "text": 识别文字,
                "confidence": 置信度,
                "success": 是否成功
            }
        """
        if not audio_path or not os.path.exists(audio_path):
            return {"text": "", "confidence": 0.0, "success": False, "error": "音频文件不存在"}

        text, confidence = self.asr.transcribe(audio_path)
        if not text:
            return {"text": "", "confidence": 0.0, "success": False, "error": "识别失败或音频为空"}

        return {
            "text": text,
            "confidence": confidence,
            "success": True
        }

    def generate_voice_reply(self, text: str) -> Optional[str]:
        """
        将AI回复转为语音
        Returns: 音频文件路径
        """
        # 截断过长文本（TTS超过200字速度慢）
        if len(text) > 200:
            short_text = text[:200] + "……更多内容请查看文字回复。"
        else:
            short_text = text
        return self.tts.speak(short_text)


# ---- 全局单例 ----
_voice_manager = None

def get_voice_manager(asr_model_size: str = "base", tts_engine: str = "pyttsx3") -> VoiceManager:
    global _voice_manager
    if _voice_manager is None:
        _voice_manager = VoiceManager(asr_model_size=asr_model_size, tts_engine=tts_engine)
    return _voice_manager


if __name__ == "__main__":
    print("[Voice] 语音模块测试")
    print("ASR 测试: 需要麦克风录音文件，请提供音频路径")
    print("TTS 测试:")
    try:
        tts = HotelTTS(engine="pyttsx3")
        path = tts.speak("您好，欢迎使用华住AI智能助手，请问有什么可以帮您？")
        if path:
            print(f"[TTS] 音频已生成: {path}")
        else:
            print("[TTS] 生成失败，请检查pyttsx3安装")
    except Exception as e:
        print(f"[TTS] 错误: {e}")
