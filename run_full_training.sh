#!/bin/bash
# Young_VideoPolicy 完整训练流程（支持自动mask标注）

set -e  # 遇到错误立即停止

echo "======================================================================="
echo "          Young_VideoPolicy - 完整训练流程"
echo "======================================================================="

# ==================== 0. 激活环境 ====================
echo ""
echo "步骤 0: 激活conda环境..."
source /home/msc/anaconda3/etc/profile.d/conda.sh
conda activate dp3

echo "✓ 环境已激活: dp3"
echo "  Python: $(python --version)"

# ==================== 1. 进入项目目录 ====================
echo ""
echo "步骤 1: 进入项目目录..."
cd /home/msc/YanghongLiu/Project/Young_VideoPolicy
echo "✓ 当前目录: $(pwd)"

# ==================== 2. 检查数据 ====================
echo ""
echo "步骤 2: 检查数据..."

HDF5_COUNT=$(ls data/raw/*.hdf5 2>/dev/null | wc -l)
MASK_COUNT=$(ls data/labels/mask_processed/*.npy 2>/dev/null | wc -l)

echo "  HDF5文件: $HDF5_COUNT 个"
echo "  Mask文件: $MASK_COUNT 个"

if [ "$HDF5_COUNT" -eq 0 ]; then
    echo "❌ 错误: 未找到HDF5文件在 data/raw/"
    echo ""
    echo "请先复制数据："
    echo "  cp /path/to/your/*.hdf5 data/raw/"
    exit 1
fi

# ==================== 2.5 检查并标注Mask ====================
if [ "$MASK_COUNT" -eq 0 ] || [ "$MASK_COUNT" -lt "$HDF5_COUNT" ]; then
    echo ""
    echo "======================================================================="
    echo "步骤 2.5: Mask标注（检测到未标注数据）"
    echo "======================================================================="
    echo "⚠️  发现未标注的数据！"
    echo "  需要标注: $(($HDF5_COUNT - $MASK_COUNT)) 个文件"
    echo ""
    echo "现在将启动 SAM + Cutie 标注工具..."
    echo "请按照说明进行手动标注："
    echo "  - 左键点击目标物体（前景）"
    echo "  - 右键点击背景"
    echo "  - 按Enter确认当前mask"
    echo "  - 按空格跳过"
    echo ""
    read -p "按Enter继续标注，或Ctrl+C取消..." 
    
    cd scripts/step2_mask_labeling
    python 1_label_mask.py
    cd ../..
    
    # 重新检查mask数量
    MASK_COUNT=$(ls data/labels/mask_processed/*.npy 2>/dev/null | wc -l)
    echo ""
    echo "✓ 标注完成！"
    echo "  当前Mask文件: $MASK_COUNT 个"
fi

echo "✓ 数据检查完成"

# ==================== 3. 坐标转换 ====================
echo ""
echo "======================================================================="
echo "步骤 3: 坐标系转换 (base → camera)"
echo "======================================================================="
cd scripts/step3_coordinate_transform
python 1_transform_to_camera_frame.py

echo "✓ 坐标转换完成"
echo "  输出: data/processed/ego_frame/*.hdf5"

# ==================== 4. 点云生成 ====================
echo ""
echo "======================================================================="
echo "步骤 4: 点云生成 ⭐ (关键步骤)"
echo "======================================================================="
cd ../step4_pointcloud_generation
python 1_generate_pointcloud.py --num_points 1024 --use_rgb

echo "✓ 点云生成完成"
echo "  输出: data/processed/dp3_format/*.hdf5"

# ==================== 5. Zarr转换 ====================
echo ""
echo "======================================================================="
echo "步骤 5: 数据格式转换 (HDF5 → Zarr)"
echo "======================================================================="
cd ../step5_data_formatting
python 2_hdf5_to_zarr.py

echo "✓ Zarr转换完成"
echo "  输出: data/processed/zarr/training_data.zarr"

# ==================== 6. 训练DP3 ====================
echo ""
echo "======================================================================="
echo "步骤 6: 开始DP3训练"
echo "======================================================================="
echo "训练配置："
echo "  任务: 3squirrels"
echo "  Epochs: 3000"
echo "  Batch Size: 128"
echo "  Device: cuda:0"
echo ""
echo "⏱️  预计耗时: 数小时（取决于GPU性能）"
echo ""

# 复制必要文件到DP3
echo "复制配置文件..."
cp /home/msc/YanghongLiu/Project/Young_VideoPolicy/lib/models/young_videopolicy_dataset.py \
   /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy/diffusion_policy_3d/dataset/

cp /home/msc/YanghongLiu/Project/Young_VideoPolicy/config/task_configs/3squirrels.yaml \
   /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy/diffusion_policy_3d/config/task/

echo "✓ 配置文件已复制"

# 运行训练
cd /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy
python train.py \
    --config-name=dp3 \
    task=3squirrels \
    training.num_epochs=3000 \
    training.device=cuda:0 \
    dataloader.batch_size=128 \
    logging.mode=online \
    checkpoint.save_ckpt=True

# ==================== 完成 ====================
echo ""
echo "======================================================================="
echo "✅ 训练流程全部完成！"
echo "======================================================================="
echo ""
echo "训练好的模型位置："
echo "  dp3/data/outputs/<时间戳>_dp3_3squirrels/"
echo ""
echo "======================================================================="
