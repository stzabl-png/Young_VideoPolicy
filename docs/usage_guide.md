# Young_VideoPolicy 使用指南

## 完整工作流程

本指南演示从原始机器人数据到训练好的策略模型的完整流程。

---

## 步骤1: 数据采集

⚠️ **注意**: 此步骤需要实际的机器人硬件

```bash
cd scripts/step1_data_collection
python 1_collect.py
```

**输出**: `data/raw/*.hdf5`

如果使用已有数据（如3_Squirrels），将HDF5文件放到`data/raw/`目录。

---

## 步骤2: Mask标注

使用SAM+Cutie标注目标物体：

```bash
cd scripts/step2_mask_labeling
python 1_label_mask.py
```

### 操作说明
1. SAM会显示首帧图像
2. 左键点击目标物体（前景）
3. 右键点击背景
4. 按Enter确认
5. Cutie自动追踪后续帧

**输出**: `data/labels/mask_processed/*.npy`

**耗时**: 约3小时（81个文件）

---

## 步骤3: 坐标系转换

将机器人base坐标转为相机ego坐标：

```bash
cd scripts/step3_coordinate_transform
python 1_transform_to_camera_frame.py
```

**配置**: 确保`config/camera_params.yaml`中的`base2cam`矩阵正确

**输出**: `data/processed/ego_frame/*.hdf5`

---

## 步骤4: 点云生成 ⭐

**最关键步骤**：从RGB+Depth+Mask生成点云

```bash
cd scripts/step4_pointcloud_generation
python 1_generate_pointcloud.py \
    --num_points 1024 \
    --use_rgb
```

### 重要参数
- `--num_points`: 采样点数（默认1024）
- `--use_rgb`: 包含RGB颜色（6通道）
- `--config`: 相机参数配置路径

**核心**:
- 使用mask过滤，只保留目标物体
- 使用相机内参K进行投影
- 最远点采样到固定点数

**输出**: `data/processed/dp3_format/*.hdf5`
- `state`: (T, 13)
- `action`: (T, 13)
- `top_camera_pc`: (T, 1024, 6)

**耗时**: 约2-3分钟（700帧）

---

## 步骤5: 数据格式化

转换为Zarr格式（高效存储）：

```bash
cd scripts/step5_data_formatting
python 2_hdf5_to_zarr.py
```

**输出**: `data/processed/zarr/training_data.zarr`

---

## 步骤6: DP3训练

训练Diffusion Policy模型：

```bash
cd scripts/step6_training
bash train_policy.sh
```

或者直接调用：

```bash
cd dp3
python train.py \
    --config-name=dp3 \
    task=young_videopolicy \
    training.num_epochs=3000 \
    dataloader.batch_size=128
```

**配置**: 编辑`config/task_configs/your_task.yaml`

**输出**: `outputs/training/`

**耗时**: 数小时（取决于数据量和GPU）

---

## 步骤7: 推理执行

使用训练好的模型：

```bash
cd scripts/step7_inference
python 1_inference.py \
    --checkpoint ../outputs/training/epoch_3000.ckpt \
    --device cuda:0
```

---

## 示例：使用3_Squirrels数据

完整演示流程（假设原始数据在`/home/msc/YanghongLiu/Data/3_Squirrels/`）：

```bash
# 1. 复制数据到raw目录
cp /home/msc/YanghongLiu/Data/3_Squirrels/*.hdf5 data/raw/

# 2. 已有mask，复制过来
cp -r /home/msc/YanghongLiu/Project/DexGraspVLA/labels/mask_processed/* \
    data/labels/mask_processed/

# 3. 跳过步骤1-2，直接转换坐标系
cd scripts/step3_coordinate_transform
python 1_transform_to_camera_frame.py

# 4. 生成点云
cd ../step4_pointcloud_generation
python 1_generate_pointcloud.py

# 5. 转Zarr
cd ../step5_data_formatting
python 2_hdf5_to_zarr.py

# 6. 训练（10个epoch测试）
cd ../../dp3
python train.py \
    --config-name=dp3 \
    task=3squirrels_test \
    training.num_epochs=10
```

---

## 数据流总览

```
Raw HDF5 (base坐标)
    ↓ Step 3
Ego Frame HDF5 (相机坐标)
    ↓ Step 4 + Mask
DP3 Format HDF5 (带点云)
    ↓ Step 5
Zarr (训练格式)
    ↓ Step 6
Trained Model
    ↓ Step 7
Inference
```

---

## 常见问题

### Q1: 点云为空或点很少？
检查：
- Mask是否正确标注
- 深度图是否有效
- 相机内参K是否准确

### Q2: 训练loss不收敛？
- 检查点云质量
- 调整学习率
- 增加训练数据

### Q3: 推理结果不理想？
- 验证训练数据分布
- 检查动作空间是否匹配
- 考虑增加训练epoch

---

详见：
- [API参考](api_reference.md)
- [故障排除](troubleshooting.md)
