#!/bin/bash
# Young_VideoPolicy - Step 6: 训练DP3策略

# 使用方法：
# bash train_policy.sh <task_name> [num_epochs] [batch_size] [device]
# 
# 示例:
# bash train_policy.sh 3squirrels 3000 128 cuda:0

TASK_NAME=${1:-"3squirrels"}
NUM_EPOCHS=${2:-3000}
BATCH_SIZE=${3:-128}
DEVICE=${4:-"cuda:0"}

echo "======================================"
echo "Young_VideoPolicy - DP3训练"
echo "======================================"
echo "任务: $TASK_NAME"
echo "Epochs: $NUM_EPOCHS"
echo "Batch Size: $BATCH_SIZE"
echo "Device: $DEVICE"
echo "======================================"


# 检查数据集类是否存在（在当前目录检查）
DATASET_FILE="../../lib/models/young_videopolicy_dataset.py"
if [ ! -f "$DATASET_FILE" ]; then
    echo "错误: 数据集文件不存在: $DATASET_FILE"
    exit 1
fi

# 确认任务配置存在（在当前目录检查）
TASK_CONFIG="../../config/task_configs/${TASK_NAME}.yaml"
if [ ! -f "$TASK_CONFIG" ]; then
    echo "错误: 任务配置不存在: $TASK_CONFIG"
    echo "请先创建: config/task_configs/${TASK_NAME}.yaml"
    exit 1
fi

# 切换到dp3目录
cd ../../dp3 || exit 1

# 复制数据集类到dp3模块
cp ../lib/models/young_videopolicy_dataset.py diffusion_policy_3d/dataset/

# 复制任务配置到dp3
cp ../config/task_configs/${TASK_NAME}.yaml diffusion_policy_3d/config/task/

# 运行训练
python train.py \
    --config-name=dp3 \
    task=$TASK_NAME \
    training.num_epochs=$NUM_EPOCHS \
    training.device=$DEVICE \
    dataloader.batch_size=$BATCH_SIZE \
    logging.mode=online \
    checkpoint.save_ckpt=True

echo "======================================"
echo "训练完成！"
echo "======================================"
echo "模型保存在: dp3/data/outputs/"
