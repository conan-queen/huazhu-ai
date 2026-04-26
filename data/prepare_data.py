"""
数据准备脚本
功能：
1. 将原始酒店FAQ数据转为LlamaFactory SFT训练格式
2. 注册自定义数据集到dataset_info.json
3. 使用GPT-4批量生成DPO偏好数据
"""
import os
import json
import time
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent


def convert_to_sft_format(raw_data: list) -> list:
    """
    将原始问答对转为LlamaFactory alpaca格式
    raw_data: [{"question": "...", "answer": "..."}]
    """
    sft_data = []
    for item in raw_data:
        sft_data.append({
            "instruction": "你是华住酒店集团的专业AI客服，请用热情专业的语气回答客人问题。",
            "input": item.get("question", ""),
            "output": item.get("answer", ""),
            "system": "你是华住酒店集团的专业AI客服助手，服务范围涵盖全季、汉庭、桔子、漫心等品牌。"
        })
    return sft_data


def register_datasets():
    """
    在LlamaFactory的dataset_info.json中注册华住数据集
    """
    # 查找LlamaFactory安装路径
    llama_factory_data_dir = BASE_DIR.parent / "LLaMA-Factory" / "data"
    if not llama_factory_data_dir.exists():
        print("[DataPrep] 未找到LLaMA-Factory/data目录，请手动注册数据集")
        print("[DataPrep] 注册格式如下：")
        print(json.dumps({
            "hotel_sft": {
                "file_name": "hotel_sft_train.json",
                "columns": {
                    "prompt": "instruction",
                    "query": "input",
                    "response": "output",
                    "system": "system"
                }
            },
            "hotel_dpo": {
                "file_name": "hotel_dpo_train.json",
                "formatting": "sharegpt",
                "columns": {
                    "messages": "conversations",
                    "chosen": "chosen",
                    "rejected": "rejected"
                },
                "tags": {
                    "role_tag": "from",
                    "content_tag": "value",
                    "user_tag": "human",
                    "assistant_tag": "gpt"
                }
            }
        }, ensure_ascii=False, indent=2))
        return

    dataset_info_path = llama_factory_data_dir / "dataset_info.json"
    with open(dataset_info_path, "r", encoding="utf-8") as f:
        dataset_info = json.load(f)

    # 注册SFT数据集
    dataset_info["hotel_sft"] = {
        "file_name": "hotel_sft_train.json",
        "columns": {"prompt": "instruction", "query": "input", "response": "output", "system": "system"}
    }
    # 注册DPO数据集
    dataset_info["hotel_dpo"] = {
        "file_name": "hotel_dpo_train.json",
        "formatting": "sharegpt",
        "columns": {"messages": "conversations", "chosen": "chosen", "rejected": "rejected"},
        "tags": {"role_tag": "from", "content_tag": "value", "user_tag": "human", "assistant_tag": "gpt"}
    }

    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)
    print(f"[DataPrep] 数据集注册成功: {dataset_info_path}")


def generate_dpo_data_with_gpt4(sft_data: list, api_key: str, max_samples: int = 100) -> list:
    """
    使用GPT-4将SFT数据的普通回答优化为偏好回答，构建DPO数据集
    
    优化方向：添加专业服务语气、结构化建议、互动引导语句
    """
    DPO_GENERATION_PROMPT = """请将以下酒店客服的基础回复优化为更专业、更有服务感的回复。

要求：
1. 增加热情的商务问候语（如"您好！感谢您咨询"）
2. 使用"您"作为称谓，语气亲切专业
3. 回复结构清晰，关键信息用加粗或分点展示
4. 结尾加入互动引导（如"请问还有其他需要了解的吗？"）
5. 如有注意事项，温馨提示客人

严格按以下JSON格式输出，不要有其他文字：
{{"optimized_answer": "优化后的回复内容"}}

用户问题：{question}
基础回复：{basic_answer}"""

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    except ImportError:
        print("[DataPrep] 未安装openai库: pip install openai")
        return []

    dpo_data = []
    samples_to_process = sft_data[:max_samples]

    print(f"[DataPrep] 使用GPT-4生成 {len(samples_to_process)} 条DPO数据...")

    for i, item in enumerate(samples_to_process):
        print(f"[DataPrep] 处理进度: {i+1}/{len(samples_to_process)}", end="\r")
        try:
            prompt = DPO_GENERATION_PROMPT.format(
                question=item["input"],
                basic_answer=item["output"]
            )
            response = client.chat.completions.create(
                model="gpt-4-turbo-preview",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500
            )
            content = response.choices[0].message.content.strip()
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            result = json.loads(content)
            optimized = result.get("optimized_answer", "")

            if optimized and optimized != item["output"]:
                dpo_data.append({
                    "conversations": [
                        {"from": "human", "value": f"{item['instruction']}\n{item['input']}"}
                    ],
                    "chosen": {"from": "gpt", "value": optimized},
                    "rejected": {"from": "gpt", "value": item["output"]}
                })
            time.sleep(0.3)
        except Exception as e:
            print(f"\n[DataPrep] 第{i+1}条处理失败: {e}")

    print(f"\n[DataPrep] DPO数据生成完成，共 {len(dpo_data)} 条有效数据")
    return dpo_data


def prepare_all(use_gpt4: bool = False, api_key: str = None):
    """执行完整数据准备流程"""
    print("[DataPrep] 开始数据准备...")

    # 1. 加载示例SFT数据
    sft_sample_path = BASE_DIR / "data" / "sft_sample.json"
    with open(sft_sample_path, "r", encoding="utf-8") as f:
        sft_sample = json.load(f)

    # 2. 保存SFT训练格式
    sft_output_path = BASE_DIR / "data" / "hotel_sft_train.json"
    with open(sft_output_path, "w", encoding="utf-8") as f:
        json.dump(sft_sample, f, ensure_ascii=False, indent=2)
    print(f"[DataPrep] SFT训练数据已保存: {sft_output_path} ({len(sft_sample)}条)")

    # 3. DPO数据
    dpo_sample_path = BASE_DIR / "data" / "dpo_sample.json"
    with open(dpo_sample_path, "r", encoding="utf-8") as f:
        dpo_sample = json.load(f)

    if use_gpt4 and api_key:
        print("[DataPrep] 使用GPT-4生成DPO数据...")
        generated_dpo = generate_dpo_data_with_gpt4(sft_sample, api_key, max_samples=50)
        all_dpo = dpo_sample + generated_dpo
    else:
        print("[DataPrep] 使用示例DPO数据（如需GPT-4生成，请传入 use_gpt4=True 和 api_key）")
        all_dpo = dpo_sample

    dpo_output_path = BASE_DIR / "data" / "hotel_dpo_train.json"
    with open(dpo_output_path, "w", encoding="utf-8") as f:
        json.dump(all_dpo, f, ensure_ascii=False, indent=2)
    print(f"[DataPrep] DPO训练数据已保存: {dpo_output_path} ({len(all_dpo)}条)")

    # 4. 注册数据集
    register_datasets()
    print("[DataPrep] 数据准备完成！")
    print("\n下一步：")
    print("1. 将 data/hotel_sft_train.json 和 data/hotel_dpo_train.json 复制到 LLaMA-Factory/data/")
    print("2. 运行 bash finetune/train_lora.sh 开始训练")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(BASE_DIR))
    import config
    prepare_all(
        use_gpt4=(config.OPENAI_API_KEY != "your_openai_key_here"),
        api_key=config.OPENAI_API_KEY
    )
