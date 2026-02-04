# 🚀 训练命令总结

## ✅ 已完成的步骤
- Step 3: 坐标转换 ✓
- Step 4: 点云生成 ✓
- Step 5: Zarr转换 ✓

## 🎯 现在开始训练

### 方法1: 使用快速训练脚本（推荐）

```bash
cd /home/msc/YanghongLiu/Project/Young_VideoPolicy
./快速训练命令.sh
```

### 方法2: 手动执行

```bash
source /home/msc/anaconda3/etc/profile.d/conda.sh
conda activate young_videopolicy
cd /home/msc/YanghongLiu/Project/Young_VideoPolicy/dp3/3D-Diffusion-Policy
python train.py \
    --config-name=dp3 \
    task=3squirrels \
    training.num_epochs=3000 \
    training.device=cuda:0 \
    dataloader.batch_size=128
```

## 📊 训练数据
- 总帧数: 5670
- Episodes: 81
- Point cloud: (5670, 1024, 3)
- State: (5670, 13)
- Action: (5670, 13)

## ⏱️ 预计时间
数小时（取决于GPU性能）

## 📁 输出位置
训练好的模型将保存在：
```
/home/msc/YanghongLiu/Project/DP3/3D-Diffusion-Policy/data/outputs/
  └── <时间戳>_dp3_3squirrels/
      └── epoch_XXXX-test_mean_score=X.XXX.ckpt
```

## 💡 常见调整

### 显存不够？
将batch_size从128改为64：
```bash
dataloader.batch_size=64
```

### 快速测试？
将epochs从3000改为10：
```bash
training.num_epochs=10
```
