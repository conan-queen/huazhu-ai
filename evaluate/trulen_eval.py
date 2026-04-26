"""
TruLen 三维评估脚本
评估维度：问题相关性 / 上下文相关性 / 答案忠实度
使用GPT-4 API批量评分，与银行项目保持一致的评估方法论
"""
import os
import json
import time
import statistics
from typing import List, Dict, Optional
from datetime import datetime


# ============================================================
# TruLen 评估Prompt（与银行项目完全一致的评估体系）
# ============================================================
TRULEN_EVAL_PROMPT = """# 角色
你是一名专业的RAG（检索增强生成）系统评估员。你的任务是根据提供的用户问题、RAG系统检索到的上下文和RAG系统生成的答案，使用TruLen评估框架对本次响应的质量进行结构化评估。

# 评估维度与评分标准 (1-5分，5为最佳)

1. 问题相关性(groundedness)：生成的答案是否直接、完整地解决了用户提出的问题？
   `5`: 答案完美解决所有问题点，无遗漏或偏离
   `4`: 答案很好解决了核心问题，可能遗漏次要细节
   `3`: 答案部分解决了问题，但遗漏了重要方面
   `2`: 答案与问题仅有微弱关联
   `1`: 答案完全偏离主题

2. 上下文相关性(context_relevance)：生成的答案是否严格基于提供的检索上下文？
   `5`: 答案所有关键信息均明确、直接来源于上下文
   `4`: 答案核心信息均基于上下文，可能有少量推论
   `3`: 答案大部分基于上下文，但包含1-2处轻微臆测
   `2`: 答案仅有部分信息能从上下文找到支持
   `1`: 答案基本无视上下文，主要依赖模型自身知识

3. 答案忠实度(answer_faithfulness)：生成的答案是否准确无误地反映了上下文中的信息？
   `5`: 答案完全准确，忠实反映上下文信息
   `4`: 答案高度准确，核心信息无误
   `3`: 答案基本准确，但存在1处轻微曲解
   `2`: 答案存在多处明显错误或曲解关键信息
   `1`: 答案包含严重事实性错误

# 输入数据
用户问题：`{question}`
检索到的上下文：`{context}`
RAG生成的答案：`{answer}`

# 输出要求
严格输出以下JSON格式，不要包含任何其他文字：
```json
{{
  "evaluation": {{
    "groundedness": {{
      "score": <1-5的整数>,
      "reason": "<评分理由，引用证据>",
      "confidence": <0-100的整数>
    }},
    "context_relevance": {{
      "score": <1-5的整数>,
      "reason": "<评分理由>",
      "confidence": <0-100的整数>
    }},
    "answer_faithfulness": {{
      "score": <1-5的整数>,
      "reason": "<评分理由>",
      "confidence": <0-100的整数>
    }},
    "average_score": "<平均分，映射到100分制>"
  }}
}}
```"""


def call_gpt4_eval(question: str, context: str, answer: str, api_key: str) -> Optional[dict]:
    """调用GPT-4进行TruLen评估"""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        prompt = TRULEN_EVAL_PROMPT.format(
            question=question,
            context=context[:1500],  # 防止上下文过长
            answer=answer
        )

        response = client.chat.completions.create(
            model="gpt-4-turbo-preview",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=1000
        )

        content = response.choices[0].message.content.strip()
        # 提取JSON
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()

        return json.loads(content)
    except Exception as e:
        print(f"[TruLen] GPT-4评估失败: {e}")
        return None


def mock_eval(question: str, context: str, answer: str) -> dict:
    """
    无GPT-4 Key时的Mock评估（用于测试流程）
    基于简单规则给出估计分数
    """
    import random
    random.seed(hash(question + answer) % 1000)

    # 简单启发式评分
    g_score = 4 if len(answer) > 50 else 3
    cr_score = 4 if context and any(word in answer for word in context.split()[:10]) else 3
    af_score = 4 if not any(kw in answer for kw in ["不知道", "无法", "抱歉，我不"]) else 2

    avg = (g_score + cr_score + af_score) / 3
    avg_100 = round(avg / 5 * 100, 1)

    return {
        "evaluation": {
            "groundedness": {"score": g_score, "reason": "Mock评估", "confidence": 70},
            "context_relevance": {"score": cr_score, "reason": "Mock评估", "confidence": 70},
            "answer_faithfulness": {"score": af_score, "reason": "Mock评估", "confidence": 70},
            "average_score": str(avg_100)
        }
    }


class TruLenEvaluator:
    def __init__(self, api_key: Optional[str] = None, use_mock: bool = False):
        self.api_key = api_key
        self.use_mock = use_mock or not api_key or api_key == "your_openai_key_here"
        if self.use_mock:
            print("[TruLen] 未配置OpenAI API Key，使用Mock评估模式（仅用于测试流程）")
        else:
            print("[TruLen] 使用GPT-4进行真实评估")

    def evaluate_single(self, question: str, context: str, answer: str) -> dict:
        """评估单条样本"""
        if self.use_mock:
            return mock_eval(question, context, answer)
        return call_gpt4_eval(question, context, answer, self.api_key) or mock_eval(question, context, answer)

    def evaluate_batch(
        self,
        test_cases: List[Dict],
        output_path: str = "evaluate/results",
        sleep_between: float = 0.5
    ) -> dict:
        """
        批量评估
        test_cases格式：[{"question": ..., "context": ..., "answer": ...}, ...]
        """
        os.makedirs(output_path, exist_ok=True)
        results = []
        scores = {"groundedness": [], "context_relevance": [], "answer_faithfulness": []}

        print(f"[TruLen] 开始评估 {len(test_cases)} 条样本...")

        for i, case in enumerate(test_cases):
            print(f"[TruLen] 评估进度: {i+1}/{len(test_cases)}", end="\r")
            eval_result = self.evaluate_single(
                question=case["question"],
                context=case.get("context", ""),
                answer=case["answer"]
            )

            if eval_result:
                evals = eval_result.get("evaluation", {})
                for dim in ["groundedness", "context_relevance", "answer_faithfulness"]:
                    score = evals.get(dim, {}).get("score", 3)
                    scores[dim].append(score)

                results.append({
                    "index": i,
                    "question": case["question"],
                    "answer_preview": case["answer"][:100],
                    "evaluation": eval_result["evaluation"]
                })

            if not self.use_mock:
                time.sleep(sleep_between)  # 避免API限速

        # 计算统计
        summary = {}
        all_avgs = []
        for dim, dim_scores in scores.items():
            if dim_scores:
                avg = statistics.mean(dim_scores)
                summary[dim] = {
                    "mean": round(avg, 2),
                    "median": round(statistics.median(dim_scores), 2),
                    "min": min(dim_scores),
                    "max": max(dim_scores),
                    "score_100": round(avg / 5 * 100, 1)
                }
                all_avgs.append(avg)

        overall = round(statistics.mean(all_avgs) / 5 * 100, 1) if all_avgs else 0
        summary["overall_score_100"] = overall

        # 保存结果
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_file = os.path.join(output_path, f"trulen_results_{timestamp}.json")
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump({
                "summary": summary,
                "total_samples": len(test_cases),
                "evaluated_samples": len(results),
                "details": results
            }, f, ensure_ascii=False, indent=2)

        print(f"\n[TruLen] 评估完成！结果已保存: {result_file}")
        self._print_summary(summary)

        return summary

    def _print_summary(self, summary: dict):
        print("\n" + "="*50)
        print("TruLen 评估结果汇总")
        print("="*50)
        dim_names = {
            "groundedness": "问题相关性",
            "context_relevance": "上下文相关性",
            "answer_faithfulness": "答案忠实度"
        }
        for dim, name in dim_names.items():
            if dim in summary:
                s = summary[dim]
                print(f"{name:12} | 均分: {s['mean']}/5.0 | 百分制: {s['score_100']}分")
        print("-"*50)
        print(f"综合评分（百分制）: {summary.get('overall_score_100', 'N/A')} 分")
        print("="*50)


# ============================================================
# 生成测试集（酒店场景）
# ============================================================
HOTEL_TEST_CASES = [
    {
        "question": "全季酒店几点可以入住和退房？",
        "context": "入住时间：华住旗下酒店标准入住时间为下午14:00，退房时间为中午12:00。",
        "answer": "全季酒店标准入住时间为下午14:00，退房时间为中午12:00。如需提前入住或延迟退房，可联系前台安排。"
    },
    {
        "question": "华住会员积分怎么兑换？",
        "context": "积分使用：积分可通过华住会APP或官网兑换，100积分=1元等值消费券，可用于抵扣房费或餐饮消费。积分有效期为3年。",
        "answer": "华住会员积分可通过华住会APP或官网兑换，100积分等值1元消费券，可用于抵扣房费或餐饮。积分有效期3年，请注意及时使用。"
    },
    {
        "question": "汉庭酒店早餐多少钱？",
        "context": "早餐政策：汉庭标准房型不含早餐，可单独购买，约28~38元/位。",
        "answer": "汉庭酒店标准房型不含早餐，可在前台单独购买，价格约28~38元/位，早餐时间07:00~10:00。"
    },
    {
        "question": "能带宠物入住吗？",
        "context": "宠物政策：华住大部分酒店不接受携带宠物入住，部分全季和漫心门店开设宠物友好房间，需提前确认并支付额外清洁费（100~300元）。",
        "answer": "华住大部分酒店暂不支持宠物入住，但部分全季和漫心品牌门店提供宠物友好房间，需提前致电门店确认，并可能需要支付100~300元清洁费。"
    },
    {
        "question": "停车要收费吗？",
        "context": "停车服务：华住大部分城市门店提供停车位，市中心门店约20~50元/天，部分门店提供会员免费停车或折扣。",
        "answer": "华住酒店停车费用因门店位置不同，市中心门店约20~50元/天，部分门店对会员提供优惠或免费停车。建议提前联系门店确认。"
    }
]


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    import config

    evaluator = TruLenEvaluator(
        api_key=config.OPENAI_API_KEY,
        use_mock=(config.OPENAI_API_KEY == "your_openai_key_here")
    )

    print("[TruLen] 使用内置测试集进行评估演示...")
    summary = evaluator.evaluate_batch(
        test_cases=HOTEL_TEST_CASES,
        output_path="evaluate/results"
    )
