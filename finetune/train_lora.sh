#!/bin/bash
# LoRA-SFT 训练启动脚本
# 使用 LlamaFactory 框架
# 运行前确保：conda activate llama-factory

echo "========================================"
echo "华住AI助手 - LoRA-SFT 训练"
echo "基础模型: Qwen2.5-7B-Instruct"
echo "========================================"

# 训练参数（参考银行项目调整）
llamafactory-cli train \
    --model_name_or_path "Qwen/Qwen2.5-7B-Instruct" \
    --model_path "./models/Qwen2.5-7B-Instruct" \
    --stage "sft" \
    --do_train true \
    --finetuning_type "lora" \
    --lora_rank 8 \
    --lora_alpha 16 \
    --lora_dropout 0.1 \
    --lora_target "q_proj,v_proj" \
    --dataset "hotel_sft" \
    --dataset_dir "./data" \
    --template "qwen" \
    --cutoff_len 1024 \
    --max_samples 100000 \
    --overwrite_cache true \
    --preprocessing_num_workers 4 \
    --output_dir "./models/hotel_lora_sft" \
    --logging_steps 10 \
    --save_steps 500 \
    --plot_loss true \
    --overwrite_output_dir true \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 5e-3 \
    --num_train_epochs 10 \
    --lr_scheduler_type "cosine" \
    --warmup_ratio 0.1 \
    --bf16 false \
    --fp16 true \
    --ddp_timeout 180000000

echo "========================================"
echo "SFT训练完成，开始合并LoRA权重..."
echo "========================================"

# 合并LoRA权重
llamafactory-cli export \
    --model_name_or_path "Qwen/Qwen2.5-7B-Instruct" \
    --adapter_name_or_path "./models/hotel_lora_sft" \
    --template "qwen" \
    --finetuning_type "lora" \
    --export_dir "./models/hotel_lora_sft_merged" \
    --export_size 2 \
    --export_legacy_format false

echo "SFT合并完成: ./models/hotel_lora_sft_merged"
echo "下一步: bash finetune/train_dpo.sh"
