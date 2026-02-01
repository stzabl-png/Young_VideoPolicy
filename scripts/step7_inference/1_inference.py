#!/usr/bin/env python3
"""
Young_VideoPolicy - Step 7: 模型推理

使用训练好的DP3模型进行推理

输入:
    - 训练好的模型checkpoint
    - 观测数据（点云 + state）

输出:
    - 预测的action序列
"""

import os
import sys
import argparse
import torch
import numpy as np
import yaml
from pathlib import Path

# 添加dp3到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'dp3'))

from diffusion_policy_3d.policy.dp3 import DP3


def load_checkpoint(checkpoint_path, device='cuda:0'):
    """加载训练好的模型"""
    print(f"加载checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 提取配置和权重
    cfg = checkpoint.get('cfg', None)
    state_dict = checkpoint.get('state_dicts', {}).get('model', None)
    
    if state_dict is None:
        raise ValueError("Checkpoint中没有找到模型权重")
    
    # 创建策略模型
    policy = DP3(cfg.policy)
    policy.load_state_dict(state_dict)
    policy.to(device)
    policy.eval()
    
    print(f"✓ 模型加载成功")
    
    return policy, cfg


def prepare_observation(point_cloud, agent_pos):
    """
    准备观测数据
    
    Args:
        point_cloud: (T, N, 6) or (N, 6) 点云
        agent_pos: (T, D) or (D,) 状态
    
    Returns:
        obs_dict: 观测字典
    """
    # 确保是批次维度
    if point_cloud.ndim == 2:
        point_cloud = point_cloud[None, ...]  # (1, N, 6)
    if agent_pos.ndim == 1:
        agent_pos = agent_pos[None, ...]  # (1, D)
    
    obs_dict = {
        'point_cloud': torch.from_numpy(point_cloud).float(),
        'agent_pos': torch.from_numpy(agent_pos).float()
    }
    
    return obs_dict


def run_inference(policy, obs_dict, device='cuda:0', num_inference_steps=10):
    """
    运行推理
    
    Args:
        policy: DP3策略模型
        obs_dict: 观测字典
        device: 设备
        num_inference_steps: DDIM采样步数
    
    Returns:
        action: (B, T, Da) 预测的动作序列
    """
    # 移动到设备
    obs_dict = {k: v.to(device) for k, v in obs_dict.items()}
    
    with torch.no_grad():
        # 推理
        action = policy.predict_action(
            obs_dict,
            num_inference_steps=num_inference_steps
        )
    
    return action.cpu().numpy()


def visualize_prediction(obs, action):
    """可视化预测结果（可选）"""
    import matplotlib.pyplot as plt
    
    # 绘制action轨迹
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # 姿态（前7维）
    axes[0].plot(action[:, :7])
    axes[0].set_title('Predicted Pose (7D)')
    axes[0].set_xlabel('Time')
    axes[0].legend([f'dim{i}' for i in range(7)])
    
    # 手指（后6维）
    axes[1].plot(action[:, 7:])
    axes[1].set_title('Predicted Finger Angles (6D)')
    axes[1].set_xlabel('Time')
    axes[1].legend([f'finger{i}' for i in range(6)])
    
    plt.tight_layout()
    plt.savefig('prediction_visualization.png')
    print("✓ 可视化已保存: prediction_visualization.png")


def main():
    parser = argparse.ArgumentParser(description="Young_VideoPolicy推理")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--device', type=str, default='cuda:0',
                       help='设备')
    parser.add_argument('--num_steps', type=int, default=10,
                       help='DDIM采样步数')
    parser.add_argument('--visualize', action='store_true',
                       help='可视化预测结果')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Young_VideoPolicy - Step 7: 模型推理")
    print("=" * 70)
    
    # 加载模型
    policy, cfg = load_checkpoint(args.checkpoint, args.device)
    
    # 示例：创建测试观测
    # 实际使用时，从真实数据或zarr文件读取
    print("\n创建测试观测...")
    point_cloud = np.random.randn(2, 1024, 6).astype(np.float32)  # (T=2, N=1024, 6)
    agent_pos = np.random.randn(2, 13).astype(np.float32)  # (T=2, 13)
    
    obs_dict = prepare_observation(point_cloud, agent_pos)
    
    # 推理
    print("\n运行推理...")
    action = run_inference(
        policy, 
        obs_dict, 
        device=args.device,
        num_inference_steps=args.num_steps
    )
    
    print(f"\n✓ 推理完成！")
    print(f"  预测action shape: {action.shape}")
    print(f"  Action range: [{action.min():.3f}, {action.max():.3f}]")
    
    # 可视化
    if args.visualize:
        visualize_prediction(obs_dict, action[0])  # 第一个batch
    
    print("\n" + "=" * 70)
    print("推理测试成功！")
    print("=" * 70)
    print("\n实际使用时：")
    print("1. 从zarr读取真实观测数据")
    print("2. 调用predict_action获取动作")
    print("3. 将动作发送到机器人执行")


if __name__ == '__main__':
    main()
