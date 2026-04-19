# -*- coding:gbk -*-
import json
from datasets import load_dataset, Features, Value
from transformers import AutoTokenizer

def get_dataset(data_path, tokenizer_name, label_map_path, max_len=512):
    # 1. 加载标签映射
    with open(label_map_path, "r") as f:
        label_info = json.load(f)
    label2id = label_info["label2id"]

    # 2. 修正后的 Features：必须包含数据集中所有的键
    features = Features({
        "id": Value("string"),
        "sample_type": Value("string"),
        "prompt": Value("string"),
        "response": Value("string"),
        "stage": Value("string"),    # 补上这一列
        "policy": Value("string"),   # 补上这一列，即使它是 null 也要定为 string
        "label": Value("string"),
        "explanation": Value("string")
    })

    # 3. 加载数据集
    raw_dataset = load_dataset(
        "json", 
        data_files=data_path, 
        split="train", 
        features=features
    )

    # 4. 初始化分词器
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def preprocess_fn(examples):
        texts = []
        labels = []
        for p, r, l in zip(examples["prompt"], examples["response"], examples["label"]):
            # 处理 null 值并拼接
            p_str = p if p is not None else ""
            r_str = r if r is not None else ""
            texts.append(f"Prompt: {p_str} [SEP] Response: {r_str}")
            # 标签转 ID
            labels.append(label2id.get(l, 0))
            
        tokenized = tokenizer(
            texts, 
            truncation=True, 
            padding=False,
            max_length=max_len
        )
        tokenized["labels"] = labels
        return tokenized

    # 5. 映射处理并移除所有原始列
    tokenized_dataset = raw_dataset.map(
        preprocess_fn, 
        batched=True, 
        remove_columns=raw_dataset.column_names
    )
    
    dataset_dict = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    return dataset_dict, tokenizer