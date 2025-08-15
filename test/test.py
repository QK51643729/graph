import os
import torch
import logging
import argparse
import numpy as np
from datetime import datetime
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    set_seed
)
from sklearn.model_selection import train_test_split
import json
import torch.distributed as dist
from tensorboardX import SummaryWriter

# 设置日志


def setup_logging(log_dir):
    """配置日志记录，保存到文件并输出到控制台"""
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_file = os.path.join(
        log_dir, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

# 自定义数据集类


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

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }

# 加载数据集


def load_custom_dataset(data_path, tokenizer, max_source_length, max_target_length):
    df = pd.read_csv(data_path)
    train_idx, valid_idx, test_idx = get_ogbn_arxiv_split()

    train_data, val_data, test_data = df.iloc[
        train_idx].reset_index(drop=True), df.iloc[valid_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)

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

# 加载模型和分词器


def load_model_and_tokenizer(model_name_or_path):
    """加载预训练模型和分词器"""
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

    return model, tokenizer

# 训练模型


def train_model(model, tokenizer, train_dataset, val_dataset, args, logger):
    """训练模型并使用tensorboardx记录训练过程"""
    # 初始化tensorboardx的SummaryWriter（仅在主进程中）
    if args.local_rank == 0 or args.local_rank == -1:
        tb_writer = SummaryWriter(
            log_dir=os.path.join(args.log_dir, "tensorboard"))
        logger.info(
            f"TensorBoard日志将保存至: {os.path.join(args.log_dir, 'tensorboard')}")
    else:
        tb_writer = None

    # 数据整理器
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        return_tensors="pt"
    )

    # 定义训练参数 - 多GPU相关配置
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,  # 每个GPU的batch size
        per_device_eval_batch_size=args.batch_size,
        total_train_batch_size=args.batch_size * args.n_gpu,  # 总batch size
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        logging_dir=os.path.join(args.log_dir, "tensorboard"),
        logging_steps=args.logging_steps,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=args.use_fp16,
        learning_rate=args.learning_rate,
        report_to="none",  # 禁用transformers自带的tensorboard集成

        # 多GPU配置
        local_rank=args.local_rank,
        dataloader_num_workers=args.num_workers,
        fp16_full_eval=args.use_fp16,
        seed=args.seed,
    )

    # 自定义回调函数，用于记录到tensorboard（仅主进程执行）
    class TensorBoardCallback:
        def __init__(self, tb_writer, local_rank):
            self.tb_writer = tb_writer
            self.global_step = 0
            self.local_rank = local_rank  # 用于判断是否为主进程

        def on_log(self, args, state, control, logs=None, **kwargs):
            # 只在主进程记录日志
            if self.local_rank != 0 and self.local_rank != -1:
                return

            # 记录训练损失
            if "loss" in logs:
                self.tb_writer.add_scalar(
                    "train/loss", logs["loss"], self.global_step)
                self.global_step += 1

        def on_evaluate(self, args, state, control, metrics=None, ** kwargs):
            # 只在主进程记录评估指标
            if self.local_rank != 0 and self.local_rank != -1:
                return

            # 记录评估指标
            if metrics is not None:
                self.tb_writer.add_scalar(
                    "eval/loss", metrics["eval_loss"], state.epoch)
                self.tb_writer.add_scalar(
                    "eval/perplexity", np.exp(metrics["eval_loss"]), state.epoch)
                if "learning_rate" in metrics:
                    self.tb_writer.add_scalar(
                        "train/learning_rate", metrics["learning_rate"], state.epoch)

    # 定义Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=3),
            # 添加自定义TensorBoard回调
            TensorBoardCallback(tb_writer, args.local_rank)
        ]
    )

    # 开始训练
    if args.local_rank == 0 or args.local_rank == -1:
        logger.info("开始训练...")
    train_results = trainer.train()

    # 只在主进程保存模型和记录日志
    if args.local_rank == 0 or args.local_rank == -1:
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

        # 关闭tensorboard writer
        if tb_writer is not None:
            tb_writer.close()

    return trainer.state.log_history


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Flan-T5模型微调脚本（支持多GPU）")
    parser.add_argument("--model_name", type=str, default="google/flan-t5-small",
                        help="预训练模型名称或路径")
    parser.add_argument("--data_path", type=str, required=True,
                        help="数据集文件路径")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="模型和结果输出目录")
    parser.add_argument("--log_dir", type=str, default="./logs",
                        help="日志目录（包含tensorboard日志）")
    parser.add_argument("--epochs", type=int, default=10,
                        help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="每个GPU的批次大小")
    parser.add_argument("--learning_rate", type=float, default=2e-5,
                        help="学习率")
    parser.add_argument("--warmup_steps", type=int, default=500,
                        help="热身步数")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="权重衰减")
    parser.add_argument("--logging_steps", type=int, default=100,
                        help="日志记录步数")
    parser.add_argument("--use_fp16", action="store_true",
                        help="是否使用混合精度训练")
    parser.add_argument("--max_source_length", type=int, default=512,
                        help="输入文本最大长度")
    parser.add_argument("--max_target_length", type=int, default=128,
                        help="目标文本最大长度")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="数据加载的工作进程数")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子，确保结果可复现")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="分布式训练的本地进程编号，由PyTorch自动分配")

    args = parser.parse_args()

    # 设置随机种子，确保结果可复现
    set_seed(args.seed)

    # 检查GPU数量
    args.n_gpu = torch.cuda.device_count() if args.local_rank == -1 else 1

    # 只在主进程创建目录和初始化日志
    if args.local_rank == 0 or args.local_rank == -1:
        # 创建输出目录
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(args.log_dir, exist_ok=True)

        # 初始化日志
        logger = setup_logging(args.log_dir)
        logger.info(f"开始Flan-T5微调任务，模型: {args.model_name}")
        logger.info(f"参数配置: {args}")
        logger.info(f"检测到的GPU数量: {args.n_gpu}")
    else:
        logger = None

    # 加载模型和分词器
    if logger is not None:
        logger.info(f"加载模型和分词器: {args.model_name}")
    model, tokenizer = load_model_and_tokenizer(args.model_name)

    # 多GPU环境下不手动指定设备，由Trainer自动处理
    # 对于分布式训练，模型会在Trainer内部自动分配到相应设备

    # 加载数据集（只在主进程记录日志）
    if logger is not None:
        logger.info(f"加载数据集: {args.data_path}")
    train_dataset, val_dataset = load_custom_dataset(
        args.data_path,
        tokenizer,
        train_test_split_ratio=0.1
    )

    if logger is not None:
        logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    # 训练模型（包含tensorboardx可视化）
    log_history = train_model(
        model, tokenizer, train_dataset, val_dataset, args, logger)

    if logger is not None:
        logger.info("微调任务完成! 可通过TensorBoard查看训练曲线")
        logger.info(
            f"启动命令: tensorboard --logdir={os.path.join(args.log_dir, 'tensorboard')}")


if __name__ == "__main__":
    main()
