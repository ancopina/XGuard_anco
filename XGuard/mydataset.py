# -*- coding:gbk -*-
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import evaluate

raw_datasets = load_dataset("json", data_files="F:/XGuard/xguard_train_open_200k.jsonl")

tokenizer = AutoTokenizer.from_pretrained("microsoft/mdeberta-v3-base")

def preprocess_function(examples):

    texts = []
    for p, r in zip(examples["prompt"], examples["response"]):
        p = p if p else ""
        r = r if r else ""
        texts.append(f"Prompt: {p} [SEP] Response: {r}")#可魔改

    return tokenizer(texts, truncation=True, padding=True, max_length=512)#padding后续看要改不

tokenized_datasets = raw_datasets.map(preprocess_function, batched=True)

# 3. 设置训练参数 (TrainingArguments)
training_args = TrainingArguments(
    output_dir="F:/XGuard/results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    evaluation_strategy="epoch", # 每个 Epoch 跑一次验证
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=True, # 开启混合精度，省显存且跑得快
)

# 4. 使用 Trainer
trainer = Trainer(
    model=AutoModelForSequenceClassification.from_pretrained("...", num_labels=13),
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    # eval_dataset=tokenized_datasets["test"], # 如果你分了测试集
    tokenizer=tokenizer,
)#安全数据中，某些严重的违规（如泄露隐私）样本可能很少。你可以自定义 Trainer 的 compute_loss 方法，给少数类样本增加权重，或者使用 Focal Loss 迫使模型关注那些被“越狱攻击”包装得很深、容易漏判的样本。

trainer.train()