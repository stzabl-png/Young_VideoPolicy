# Young_VideoPolicy 安装指南

## 环境要求

- Ubuntu 20.04+
- CUDA 12.1+
- Conda / Mamba
- 至少16GB RAM
- NVIDIA GPU推荐

## 安装步骤

### 1. 克隆项目（如果使用Git）
```bash
cd /home/msc/YanghongLiu/Project
# 项目已在: Young_VideoPolicy/
```

### 2. 创建Conda环境
```bash
cd Young_VideoPolicy
conda env create -f environment.yml
conda activate young_videopolicy
```

**预计时间**: 10-15分钟

### 3. 下载模型权重

#### SAM模型
```bash
mkdir -p third_party/SAM/weights
cd third_party/SAM/weights
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

#### Cutie模型
```bash
mkdir -p third_party/Cutie/weights
# Cutie权重会在首次运行时自动下载
```

#### HaWoR模型（可选）
如果需要手部姿态估计：
```bash
# HaWoR已单独安装在 /home/msc/YanghongLiu/Project/HaWoR
# 可以软链接或作为子模块使用
ln -s /home/msc/YanghongLiu/Project/HaWoR third_party/HaWoR
```

### 4. 配置相机参数

编辑 `config/camera_params.yaml`：

```yaml
intrinsics:
  fx: 600.0  # ⚠️ 需要相机标定
  fy: 600.0
  cx: 320.0
  cy: 240.0

extrinsics:
  base2cam: [[...]]  # ⚠️ 需要外参标定
```

**建议**: 进行相机标定以获得准确的参数

### 5. 链接DP3模块

```bash
# 方案A: 软链接
ln -s /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy dp3

# 方案B: 复制（修改时不影响原项目）
cp -r /home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy dp3
```

### 6. 验证安装

```bash
# 测试点云生成
cd scripts/step4_pointcloud_generation
python 1_generate_pointcloud.py --help

# 测试环境
python -c "import torch; import pytorch3d; import zarr; print('✅ 环境正常')"
```

## 故障排除

### 问题1: PyTorch3D安装失败
```bash
# 使用pip安装预编译版本
pip install pytorch3d -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu121_pyt241/download.html
```

### 问题2: CUDA版本不匹配
检查CUDA版本：
```bash
nvcc --version
nvidia-smi
```

如果CUDA不是12.1，修改`environment.yml`中的`pytorch-cuda`版本

### 问题3: SAM内存不足
减少批处理大小或使用更小的SAM模型（vit_b）

## 下一步

环境配置完成后，参见：
- [使用指南](usage_guide.md)
- [快速开始](../README.md)
