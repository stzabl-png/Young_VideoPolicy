# Young_VideoPolicy

基于3D点云的机器人操作策略训练框架，使用DP3 (Diffusion Policy 3D)进行训练。

## 📋 项目简介

本项目实现了从机器人采集数据到策略训练的完整流程：
1. 数据采集（HDF5格式）
2. Mask标注（SAM + Cutie）
3. 坐标系转换（base → camera）
4. 点云生成
5. 数据格式化（Zarr）
6. DP3策略训练

## 🚀 快速开始

### 环境要求
- Ubuntu 20.04+
- CUDA 12.1+
- Python 3.8
- Conda

### 安装步骤

1. **克隆项目**
```bash
git clone https://github.com/YOUR_USERNAME/Young_VideoPolicy.git
cd Young_VideoPolicy
```

2. **创建环境**
```bash
conda create -n young_videopolicy python=3.8
conda activate young_videopolicy
```

3. **安装依赖**
```bash
# 安装PyTorch (CUDA 12.1)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# 安装PyTorch3D
pip install pytorch3d

# 安装其他依赖
pip install -r requirements.txt

# 安装SAM和Cutie（用于mask标注）
pip install segment-anything opencv-contrib-python
pip install git+https://github.com/hkchengrex/Cutie.git
```

4. **下载SAM模型**
```bash
mkdir -p data/models
cd data/models
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
cd ../..
```

### 数据准备

1. 将HDF5数据文件放入 `data/raw/`
```bash
cp /path/to/your/*.hdf5 data/raw/
```

## 📚 使用方法

### 完整训练流程

运行一键训练脚本：
```bash
./run_full_training.sh
```

流程说明：
1. **Mask标注**：如果缺少mask文件，会自动启动SAM+Cutie进行标注
2. **坐标转换**：将base坐标系转换为camera坐标系
3. **点云生成**：从深度图生成点云数据
4. **Zarr转换**：将HDF5转换为Zarr格式
5. **DP3训练**：开始策略训练

### 单独运行各步骤

#### Step 3: 坐标转换
```bash
cd scripts/step3_coordinate_transform
python 1_transform_to_camera_frame.py
```

#### Step 4: 点云生成
```bash
cd scripts/step4_pointcloud_generation
python 1_generate_pointcloud.py --num_points 1024 --use_rgb
```

#### Step 5: Zarr转换
```bash
cd scripts/step5_data_formatting
python 2_hdf5_to_zarr.py
```

#### Step 6: 训练
```bash
cd scripts/step6_training
bash train_policy.sh 3squirrels 3000 128 cuda:0
```

## 📁 项目结构

```
Young_VideoPolicy/
├── data/
│   ├── raw/                    # 原始HDF5数据
│   ├── labels/                 # Mask标注
│   │   ├── mask/               # 单帧mask
│   │   └── mask_processed/     # 视频追踪mask
│   ├── models/                 # SAM模型权重
│   └── processed/              # 中间处理数据
├── config/
│   ├── camera_params.yaml      # 相机参数
│   └── task_configs/           # 任务配置
├── scripts/
│   ├── step2_mask_labeling/    # Mask标注
│   ├── step3_coordinate_transform/  # 坐标转换
│   ├── step4_pointcloud_generation/ # 点云生成
│   ├── step5_data_formatting/  # 数据格式化
│   └── step6_training/         # DP3训练
├── lib/
│   ├── utils/                  # 工具函数
│   └── models/                 # 模型定义
├── run_full_training.sh        # 一键训练脚本
└── README.md
```

## ⚙️ 配置说明

### 相机参数
编辑 `config/camera_params.yaml`：
```yaml
camera:
  K: [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
  depth_scale: 1000.0
  workspace:
    x_range: [0.65, 1.1]
    y_range: [0.45, 0.66]
    z_range: [-0.7, 0.0]
```

### 训练配置
编辑 `config/task_configs/3squirrels.yaml`：
```yaml
name: 3squirrels
dataset_path: /path/to/training_data.zarr
obs_dim: 1024
action_dim: 13
```

## 🐛 故障排查

### 1. OpenCV GUI错误
```bash
# 确保安装了完整版OpenCV
pip uninstall opencv-python-headless -y
pip install opencv-contrib-python
```

### 2. 磁盘空间不足
```bash
# 清理旧的checkpoint
rm -rf /path/to/DP3/data/outputs/old_runs/

# 或配置只保存最优checkpoint
checkpoint.topk.k=1
```

### 3. CUDA内存不足
```bash
# 减小batch size
dataloader.batch_size=64
```

## 📊 性能指标

- Mask标注速度: ~8文件/分钟
- 坐标转换: 19.49 it/s
- 点云生成: 12.33 it/s
- Zarr转换: 1974 it/s

## 🔗 相关项目

- [DP3 (3D Diffusion Policy)](https://github.com/YanjieZe/3D-Diffusion-Policy)
- [SAM (Segment Anything Model)](https://github.com/facebookresearch/segment-anything)
- [Cutie (Video Object Segmentation)](https://github.com/hkchengrex/Cutie)

## 📝 许可证

MIT License

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

如有问题，请通过Issue联系。
