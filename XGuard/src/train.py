# -*- coding:gbk -*-
import os
import torch
from transformers import (
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
from dataset import get_dataset
from trainer_utils import compute_metrics

# 启用 HF 镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def run_train():
    # --- 配置区 ---
    MODEL_NAME = "microsoft/mdeberta-v3-base"
    DATA_PATH = "data/xguard_train_open_200k.jsonl"
    LABEL_MAP = "data/map.json"
    OUTPUT_DIR = "results/mdeberta_v1"

    # 1. 准备数据
    print(">>> 正在加载并分词数据...")
    dataset_dict, tokenizer = get_dataset(DATA_PATH, MODEL_NAME, LABEL_MAP)

    # 2. 初始化模型
    print(f">>> 正在加载预训练模型: {MODEL_NAME}")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=29 # 对应你的 29 个安全风险类别
    )

    # 3. 训练超参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        learning_rate=2e-5,
        per_device_train_batch_size=4, # 如果 24G 显存可以设为 16
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        fp16=True,             # 混合精度，显存优化关键
        logging_steps=100,
        save_total_limit=2,    # 只保留最后两个 checkpoint，防止 F 盘爆满
        report_to="tensorboard"
    )

    # 4. 动态补齐 (Data Collator)
    # 
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # 5. 实例化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset_dict["train"],
        eval_dataset=dataset_dict["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )


    # --- 硬件检测代码开始 ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("="*30)
    print(f">>> 当前计算设备: {device.upper()}")
    if device == "cuda":
        print(f">>> 显卡型号: {torch.cuda.get_device_name(0)}")
        print(f">>> 显存总量: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print(">>> 【警告】未检测到 GPU，正在使用 CPU 运行！")
        print(">>> 如果你有 NVIDIA 显卡，请检查 CUDA 驱动或 PyTorch 版本。")
    print("="*30)
    # --- 硬件检测代码结束 ---

    # 6. 执行训练
    print(">>> 训练开始...")
    trainer.train()
    
    # 7. 永久保存
    trainer.save_model("results/final_model")
    tokenizer.save_pretrained("results/final_model")
    print(">>> 训练完成！模型保存在 results/final_model")

if __name__ == "__main__":
    run_train()