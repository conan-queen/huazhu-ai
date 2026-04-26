# 华住 AI 智能助手

基于 **Agent + RAG + Tool Calling + 多模态** 的酒店智能问答系统  
技术栈：Qwen2.5-7B · LlamaFactory LoRA微调 · FAISS · CLIP · Whisper · Gradio

---

## 项目结构

```
huazhu_ai/
├── app.py                  # 主程序入口（Gradio界面）
├── config.py               # 全局配置
├── requirements.txt        # 依赖列表
├── modules/
│   ├── agent.py            # Agent调度层（ReAct范式）
│   ├── tools.py            # Tool Calling工具集
│   ├── rag.py              # RAG知识库检索
│   ├── clip_search.py      # CLIP以图搜房
│   ├── voice.py            # ASR语音识别 + TTS语音合成
│   └── chat_manager.py     # 多轮对话管理
├── data/
│   ├── prepare_data.py     # 数据准备脚本
│   ├── sft_sample.json     # SFT训练数据示例
│   └── dpo_sample.json     # DPO训练数据示例
├── finetune/
│   ├── train_lora.sh       # LoRA微调启动脚本
│   └── lora_config.yaml    # 训练参数配置
├── evaluate/
│   └── trulen_eval.py      # TruLen三维评估
└── knowledge_base/
    └── hotel_faq.txt       # 酒店知识库示例数据
```

---

## 快速开始

### 1. 安装依赖
```bash
pip install -r requirements.txt
```

### 2. 配置模型路径
编辑 `config.py`，填入你的模型路径和API Key

### 3. 构建知识库
```bash
python modules/rag.py --build
```

### 4. 启动应用
```bash
python app.py
```
浏览器打开 http://localhost:7860

---

## 模型微调（可选）

```bash
# 1. 准备数据
python data/prepare_data.py

# 2. 启动LoRA-SFT训练
bash finetune/train_lora.sh
```

---

## 面试要点速查

| 模块 | 核心技术 | 对应岗位要求 |
|------|---------|------------|
| Agent | ReAct范式，动态工具调度 | Agent系统架构 |
| RAG | bge-large-zh + FAISS | RAG知识库问答 |
| Tool Calling | 房价/天气/POI三工具 | Tool Calling |
| CLIP搜图 | ViT-B/32余弦相似度 | 多模态应用 |
| 语音交互 | Whisper ASR + pyttsx3 TTS | AI交互式搜索 |
| LoRA微调 | Qwen2.5-7B + LlamaFactory | SFT/LoRA经验 |
| TruLen评估 | 三维GPT-4评分 | 效果评测迭代 |
