import os
import pandas as pd
import torch
import logging
import argparse
import pickle
from ogb.nodeproppred import NodePropPredDataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq
)
from train import OgbnArxivDataset, load_custom_dataset


def get_ogbn_arxiv_split():
    dataset = NodePropPredDataset(name='ogbn-arxiv')

    split_idx = dataset.get_idx_split()
    train_idx, valid_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
    return train_idx, valid_idx, test_idx


def setup_logging():
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def load_custom_dataset(data_path, tokenizer, max_source_length, max_target_length):
    df = pd.read_csv(data_path)
    train_idx, valid_idx, test_idx = get_ogbn_arxiv_split()

    train_data, val_data, test_data = df.iloc[
        train_idx].reset_index(drop=True), df.iloc[valid_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

    # 数据集中是否有空值
    if train_data.isnull().values.any():
        print("训练集中存在缺失值，建议作进一步处理。")
    if val_data.isnull().values.any():
        print("验证集中存在缺失值，建议作进一步处理。")
    if test_data.isnull().values.any():
        print("测试集中存在缺失值，建议作进一步处理。")

    train_x = train_data['input'].to_list()
    train_y = train_data['label'].to_list()
    val_x = val_data['input'].to_list()
    val_y = val_data['label'].to_list()
    test_x = test_data['input'].to_list()
    test_y = test_data['label'].to_list()

    train_dataset = OgbnArxivDataset(
        train_x, train_y, tokenizer, max_source_length, max_target_length)
    val_dataset = OgbnArxivDataset(
        val_x, val_y, tokenizer, max_source_length, max_target_length)
    test_dataset = OgbnArxivDataset(
        test_x, test_y, tokenizer, max_source_length, max_target_length)

    return train_dataset, val_dataset, test_dataset


def load_best_model(model_path):
    """加载最优模型和分词器"""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    return model, tokenizer


def test_model():
    # 设置日志
    logger = setup_logging()

    # 解析命令行参数
    parser = argparse.ArgumentParser(description="测试最优模型")
    parser.add_argument("--model_path", type=str, default="./results/final_model",
                        help="最优模型路径")
    parser.add_argument("--data_path", type=str, default="./dataset/ogbn_arxiv/data.csv",
                        help="数据集文件路径")
    parser.add_argument("--max_source_length", type=int, default=512,
                        help="输入文本最大长度")
    parser.add_argument("--max_target_length", type=int, default=32,
                        help="目标文本最大长度")
    args = parser.parse_args()

    logger.info(f"加载最优模型: {args.model_path}")
    model, tokenizer = load_best_model(args.model_path)

    logger.info(f"加载测试数据集: {args.data_path}")
    _, _, test_dataset = load_custom_dataset(
        args.data_path,
        tokenizer,
        args.max_source_length,
        args.max_target_length
    )

    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        return_tensors="pt"
    )

    # 训练参数
    training_args = TrainingArguments(
        output_dir="./results/test_output",
        per_device_eval_batch_size=2,  # 减小批次大小避免OOM
        fp16=False,
        report_to="none"
    )

    # 初始化Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator
    )

    logger.info("开始测试...")
    predictions, labels, metrics = trainer.predict(test_dataset=test_dataset)

    # 保存预测结果
    os.makedirs("./results/predictions", exist_ok=True)
    with open("./results/predictions/predictions.pkl", "wb") as f:
        pickle.dump(predictions, f)
    with open("./results/predictions/labels.pkl", "wb") as f:
        pickle.dump(labels, f)
    with open("./results/predictions/metrics.pkl", "wb") as f:
        pickle.dump(metrics, f)

    logger.info(f"测试完成! 结果已保存到: ./results/predictions")
    logger.info(f"测试指标: {metrics}")


if __name__ == "__main__":
    test_model()
