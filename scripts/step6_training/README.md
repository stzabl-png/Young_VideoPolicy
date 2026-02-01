# Young_VideoPolicy - Step 6: DP3训练

## 使用方法

### 1. 准备数据
确保已完成Step 5，Zarr数据已生成：
```bash
ls -la ../../data/processed/zarr/training_data.zarr
```

### 2. 配置任务
编辑任务配置：`../../config/task_configs/3squirrels.yaml`

确认：
- 数据路径正确
- shape_meta匹配数据
- horizon和batch_size合理

### 3. 运行训练
```bash
bash train_policy.sh 3squirrels 3000 128 cuda:0
```

参数：
- `3squirrels`: 任务名
- `3000`: epochs数量
- `128`: batch size
- `cuda:0`: GPU设备

### 4. 监控训练
训练日志会显示：
- Loss曲线
- 验证分数
- Checkpoint保存位置

### 5. 输出
训练好的模型保存在：
```
dp3/data/outputs/<timestamp>_dp3_3squirrels/
├── epoch=xxxx-test_mean_score=x.xxx.ckpt
└── logs/
```

## 训练参数调整

编辑`dp3/diffusion_policy_3d/config/dp3.yaml`：

```yaml
training:
  num_epochs: 3000
  lr: 1.0e-4
  batch_size: 128
  device: "cuda:0"
```

## 故障排除

### 内存不足
减小batch_size：
```bash
bash train_policy.sh 3squirrels 3000 64 cuda:0
```

### CUDA错误
检查GPU可用性：
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

### 数据加载错误
验证Zarr文件：
```bash
python -c "import zarr; z = zarr.open('../../data/processed/zarr/training_data.zarr'); print(z.tree())"
```
