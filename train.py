import os
from matplotlib import pyplot as plt
import torch
import logging
import argparse
import numpy as np
import pandas as pd
from ogb.nodeproppred import NodePropPredDataset
from datetime import datetime
import ujson as json
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback
)
from accelerate import Accelerator
import warnings
warnings.filterwarnings("ignore")


def setup_logging(args):
    logger = logging.getLogger()
    logger.setLevel(logging.ERROR)

    # 避免重复添加处理器
    if logger.handlers:
        return logger

    if args.is_main_process:
        logger.setLevel(logging.INFO)
        os.makedirs(args.log_dir, exist_ok=True)
        formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(message)s")
        log_file = os.path.join(
            args.log_dir, f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setFormatter(formatter)
        file_handler.setLevel(logging.INFO)

        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.INFO)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
    return logger


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    from transformers import set_seed
    set_seed(seed)


def get_ogbn_arxiv_split():
    dataset = NodePropPredDataset(name='ogbn-arxiv')

    split_idx = dataset.get_idx_split()
    train_idx, valid_idx, test_idx = split_idx["train"], split_idx["valid"], split_idx["test"]
    return train_idx, valid_idx, test_idx


def load_model_and_tokenizer(model_name_or_path):
    """加载预训练模型和分词器"""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

    return model, tokenizer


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


def train_model(model, tokenizer, train_dataset, val_dataset, args, logger):
    """训练模型并返回训练历史"""
    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        return_tensors="pt"
    )

    # 定义训练参数 - 移除TensorBoard相关配置，添加多GPU支持
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=False,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        # total_train_batch_size=args.batch_size * args.n_gpu,  # 总批次大小
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        save_strategy="steps",
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_total_limit=5,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=args.use_fp16,
        learning_rate=args.learning_rate,
        report_to="tensorboard",  # 禁用所有报告工具，包括TensorBoard
        # local_rank=args.local_rank,  # 多GPU支持
        dataloader_num_workers=args.num_workers,
        dataloader_persistent_workers=True,
        dataloader_pin_memory=True,
        ddp_find_unused_parameters=False,
        dataloader_drop_last=True,
        seed=args.seed
    )

    # 定义Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)]
    )

    logger.info("开始训练...")
    train_results = trainer.train()

    # 保存模型
    logger.info("保存模型...")
    trainer.save_model(os.path.join(args.output_dir, "final_model"))
    tokenizer.save_pretrained(os.path.join(args.output_dir, "final_model"))

    # 评估
    logger.info("评估模型...")
    eval_results = trainer.evaluate()

    # 记录训练和评估结果
    logger.info(f"训练结果: {train_results.metrics}")
    logger.info(f"评估结果: {eval_results}")

    # 保存训练历史
    history_path = os.path.join(args.log_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump({
            "train": train_results.metrics,
            "eval": eval_results
        }, f, ensure_ascii=False, indent=2)

    return trainer


def test_model(trainer, test_dataset, logger):
    """用最佳模型进行测试"""

    # 重新加载模型和分词器

    predictions, labels, metrics = trainer.predict(test_dataset=test_dataset)

    import pickle
    if not os.path.exists("./results/predictions"):
        os.makedirs("./results/predictions")

    # 保存预测结果
    with open("./results/predictions/predictions.pkl", "wb") as f:
        pickle.dump(predictions, f)

    # 保存真实标签
    with open("./results/predictions/labels.pkl", "wb") as f:
        pickle.dump(labels, f)

    # 保存评估指标
    with open("./results/predictions/metrics.pkl", "wb") as f:
        pickle.dump(metrics, f)

    logger.info(f"测试结果已保存到: ./results/predictions")


class OgbnArxivDataset(Dataset):
    def __init__(self, x, y, tokenizer, max_source_length=512, max_target_length=32):
        self.x = x
        self.y = y
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        text = str(self.x[idx])
        label = str(self.y[idx])

        if text is None or label is None:
            raise ValueError(f"发现None值在索引 {idx} 处")
        # 编码文本
        encoding = self.tokenizer(
            text,
            max_length=self.max_source_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # 编码标签
        label_encoding = self.tokenizer(
            label,
            max_length=self.max_target_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        # 转换为张量并删除批次维度
        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()
        labels = label_encoding['input_ids'].flatten()

        # 将标签中的填充值设置为-100，这样在计算损失时会被忽略
        labels[labels == self.tokenizer.pad_token_id] = -100

        if torch.isnan(input_ids).any() or torch.isinf(input_ids).any():
            raise ValueError(f"检测到NaN或者Inf在输入张量，索引为 {idx}")
        if torch.isnan(labels).any() or torch.isinf(labels).any():
            raise ValueError(f"检测到NaN或者Inf在标签张量，索引为 {idx}")

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Flan-T5模型微调脚本")
    parser.add_argument("--model_name", type=str, default="google/flan-t5-base",
                        help="预训练模型名称或路径")
    parser.add_argument("--data_path", type=str, default="./dataset/ogbn_arxiv/data.csv",
                        help="数据集文件路径")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="模型和结果输出目录")
    parser.add_argument("--log_dir", type=str, default="./logs",
                        help="日志目录")
    parser.add_argument("--epochs", type=int, default=10,
                        help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=24,
                        help="每个GPU的批次大小")
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                        help="学习率")
    parser.add_argument("--warmup_steps", type=int, default=100,
                        help="热身步数")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="权重衰减")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2,
                        help="梯度累积")
    parser.add_argument("--logging_steps", type=int, default=100,
                        help="日志记录步数")
    parser.add_argument("--use_fp16", action="store_true",
                        help="是否使用混合精度训练")
    parser.add_argument("--max_source_length", type=int, default=512,
                        help="输入文本最大长度")
    parser.add_argument("--max_target_length", type=int, default=32,
                        help="目标文本最大长度")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="数据加载的工作进程数")

    # parser.add_argument("--local_rank", type=int, default=-1,
    #                     help="分布式训练的本地进程编号，由PyTorch自动分配")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子，确保结果可复现")

    args = parser.parse_args()
    args.n_gpu = torch.cuda.device_count()
    # print(f"进程编号: {accelerator.process_index}")
    set_seed(args.seed)
    args.is_main_process = Accelerator().process_index == 0

    # 初始化日志
    # logger = setup_logging(args.log_dir, is_main_process)
    logger = setup_logging(args)

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    logger.info(f"开始Flan-T5微调任务，模型: {args.model_name}")
    logger.info(f"参数配置: {args}")
    logger.info(f"使用设备: {'GPU' if args.n_gpu > 0 else 'CPU'}")
    logger.info(f"检测到的GPU数量: {args.n_gpu}")

    # 加载模型和分词器
    logger.info(f"加载模型和分词器: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(args.model_name)

    logger.info(f"加载数据集: {args.data_path}")
    train_dataset, val_dataset, test_dataset = load_custom_dataset(
        args.data_path,
        tokenizer,
        args.max_source_length,
        args.max_target_length
    )

    logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    # 训练模型
    best_model = train_model(
        model, tokenizer, train_dataset, val_dataset, args, logger)
    logger.info("微调任务完成!")

    test_model(best_model, test_dataset, logger)


if __name__ == "__main__":
    main()
