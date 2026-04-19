# -*- coding:gbk -*-
import numpy as np
import evaluate

def compute_metrics(eval_pred):
    metric_f1 = evaluate.load("f1")
    metric_acc = evaluate.load("accuracy")
    
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    # 计算宏平均 F1，对小样本分类更公平
    f1 = metric_f1.compute(predictions=predictions, references=labels, average="macro")["f1"]
    acc = metric_acc.compute(predictions=predictions, references=labels)["accuracy"]
    
    return {
        "accuracy": acc,
        "f1_macro": f1
    }