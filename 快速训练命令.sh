#!/bin/bash
# 快速训练命令 - 已准备好数据后直接运行

echo "激活环境..."
source /home/msc/anaconda3/etc/profile.d/conda.sh
conda activate young_videopolicy

echo "复制配置文件..."
cp /home/msc/YanghongLiu/Project/Young_VideoPolicy/lib/models/young_videopolicy_dataset.py \
   /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy/diffusion_policy_3d/dataset/

cp /home/msc/YanghongLiu/Project/Young_VideoPolicy/config/task_configs/3squirrels.yaml \
   /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy/diffusion_policy_3d/config/task/

echo "开始训练..."
cd /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy
python train.py \
    --config-name=dp3 \
    task=3squirrels \
    training.num_epochs=3000 \
    training.device=cuda:0 \
    dataloader.batch_size=128

echo "训练完成！"
