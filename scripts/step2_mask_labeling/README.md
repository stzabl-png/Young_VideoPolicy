# Young_VideoPolicy - Step 2: Mask标注

## 工具
- **SAM** (Segment Anything Model): 首帧目标分割
- **Cutie**: 视频追踪分割

## 使用方法

### 1. 准备
确保已安装SAM和Cutie，模型权重已下载

### 2. 运行标注
```bash
python 1_label_mask.py
```

### 3.操作指南

#### SAM标注（首帧）
- **左键点击**: 添加前景点（目标物体）
- **右键点击**: 添加背景点
- **Enter**: 确认当前mask
- **空格**: 跳过当前文件
- **Ctrl+Z**: 撤销上一个点

#### Cutie追踪
SAM完成首帧标注后，Cutie自动追踪后续帧

### 4. 输出
- `../../data/labels/mask/`: SAM首帧mask
- `../../data/labels/mask_processed/`: Cutie追踪后的完整mask序列

## 注意事项
- 确保视频质量良好
- 目标物体清晰可见
- 追踪过程中如有错误帧，可重新标注
