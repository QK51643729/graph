#!/bin/bash


#SBATCH -J t5-graph        # 作业名称
#SBATCH -n 1               # 申请1个节点
#SBATCH -p batch           # 使用batch分区
#SBATCH -c 4               # 每个任务4个CPU核心
#SBATCH --gres=gpu:4       # 申请4个GPU

source activate graph

LOG_FILE="nohup.log"

# 启动训练并将输出重定向到日志文件
echo "开始启动多卡训练，日志将保存到 $LOG_FILE"
# nohup torchrun --nproc_per_node=4 train.py  > "$LOG_FILE" 2>&1 &

echo "查看日志: tail -f $LOG_FILE"
accelerate launch --num_processes=4 --num_machines=1 --mixed_precision=no --dynamo_backend=no train.py > "$LOG_FILE" 2>&1
# # 显示后台进程ID
# echo "训练已在后台启动，进程ID: $!"
# echo "停止训练: kill $!"
