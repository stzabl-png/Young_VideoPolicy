#!/usr/bin/env python3
"""
Young_VideoPolicy - Step 4: 点云生成

从RGB+Depth+Mask生成点云数据，用于DP3训练

输入:
    - data/processed/ego_frame/*.hdf5 (RGB, Depth, State, Action)
    - data/labels/mask_processed/*.npy (Mask)
    - config/camera_params.yaml (相机内参K)

输出:
    - data/processed/dp3_format/*.hdf5 (State, Action, PointCloud)

作者: Young_VideoPolicy Team
参考: VideoPolicy/robot_data/scripts4_convert_to_training_data/2_adapt_dp3.py
"""

import os
import sys
import h5py
import numpy as np
import yaml
from tqdm import tqdm
import torch
import pytorch3d.ops as torch3d_ops

# 添加lib到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from lib.utils.pointcloud import (
    depth_mask_to_pointcloud,
    farthest_point_sampling,
    add_rgb_to_pointcloud
)


def load_camera_params(config_path):
    """加载相机参数"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    K = np.array(config['intrinsics']['K_matrix'])
    depth_scale = config['depth']['scale']
    workspace = config.get('workspace', None)
    
    return K, depth_scale, workspace


def process_single_file(hdf5_path, mask_path, output_path, K, depth_scale, 
                       num_points=1024, use_rgb=True, workspace=None):
    """
    处理单个HDF5文件，生成点云
    
    Args:
        hdf5_path: 输入HDF5路径
        mask_path: Mask路径（.npy）
        output_path: 输出HDF5路径
        K: 相机内参矩阵 (3, 3)
        depth_scale: 深度缩放因子
        num_points: 目标点云数量
        use_rgb: 是否包含RGB
        workspace: 工作空间限制 (可选)
    """
    # 读取mask
    if not os.path.exists(mask_path):
        print(f"警告: Mask文件不存在 {mask_path}")
        return False
    
    mask = np.load(mask_path)  # (T, H, W)
    
    # 读取HDF5数据
    with h5py.File(hdf5_path, 'r') as f:
        rgb = f['top_camera_rgb'][:]     # (T, H, W, 3)
        depth = f['top_camera_depth'][:] # (T, H, W)
        state = f['state'][:]             # (T, D_state)
        action = f['action'][:]           # (T, D_action)
    
    T = len(rgb)
    assert len(mask) == T, f"Mask帧数 ({len(mask)}) != RGB帧数 ({T})"
    
    # 逐帧生成点云
    pointclouds = []
    for t in tqdm(range(T), desc=f"  生成点云", leave=False, ncols=80):
        # 1. 从depth+mask生成xyz点云
        xyz = depth_mask_to_pointcloud(
            depth[t], 
            mask[t], 
            K, 
            depth_scale=depth_scale
        )
        
        # 2. 可选：工作空间裁剪
        if workspace is not None:
            x_min, x_max = workspace['x_range']
            y_min, y_max = workspace['y_range']
            z_min, z_max = workspace['z_range']
            
            valid = (
                (xyz[:, 0] > x_min) & (xyz[:, 0] < x_max) &
                (xyz[:, 1] > y_min) & (xyz[:, 1] < y_max) &
                (xyz[:, 2] > z_min) & (xyz[:, 2] < z_max)
            )
            xyz = xyz[valid]
        
        # 3. 添加RGB（如果需要）
        if use_rgb and len(xyz) > 0:
            pc = add_rgb_to_pointcloud(xyz, rgb[t], depth[t], mask[t], K)
        else:
            pc = xyz
        
        # 4. 下采样到固定点数
        pc_sampled = farthest_point_sampling(
            pc, 
            num_points=num_points,
            use_cuda=torch.cuda.is_available()
        )
        
        pointclouds.append(pc_sampled)
    
    pointclouds = np.stack(pointclouds, axis=0)  # (T, N, 6) or (T, N, 3)
    
    # 保存到新的HDF5
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('state', data=state)
        f.create_dataset('action', data=action)
        f.create_dataset('top_camera_pc', data=pointclouds)
    
    print(f"  ✓ 保存: {os.path.basename(output_path)}")
    print(f"    点云形状: {pointclouds.shape}")
    
    return True


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="生成点云数据")
    parser.add_argument('--input_dir', type=str, 
                       default='../../data/processed/ego_frame',
                       help='输入HDF5目录')
    parser.add_argument('--mask_dir', type=str,
                       default='../../data/labels/mask_processed',
                       help='Mask目录')
    parser.add_argument('--output_dir', type=str,
                       default='../../data/processed/dp3_format',
                       help='输出目录')
    parser.add_argument('--config', type=str,
                       default='../../config/camera_params.yaml',
                       help='相机参数配置')
    parser.add_argument('--num_points', type=int, default=1024,
                       help='点云采样数量')
    parser.add_argument('--use_rgb', action='store_true', default=True,
                       help='是否包含RGB（6通道）')
    
    args = parser.parse_args()
    
    # 转为绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, args.input_dir)
    mask_dir = os.path.join(script_dir, args.mask_dir)
    output_dir = os.path.join(script_dir, args.output_dir)
    config_path = os.path.join(script_dir, args.config)
    
    print("=" * 70)
    print("Young_VideoPolicy - Step 4: 点云生成")
    print("=" * 70)
    
    # 加载相机参数
    print("\n1. 加载相机参数...")
    K, depth_scale, workspace = load_camera_params(config_path)
    print(f"   相机内参K:\n{K}")
    print(f"   深度缩放: {depth_scale}")
    if workspace:
        print(f"   工作空间: {workspace}")
    
    # 查找所有HDF5文件
    print(f"\n2. 扫描输入文件...")
    hdf5_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in sorted(files):
            if file.endswith('.hdf5'):
                hdf5_path = os.path.join(root, file)
                rel_path = os.path.relpath(root, input_dir)
                hdf5_files.append((hdf5_path, rel_path, file))
    
    print(f"   找到 {len(hdf5_files)} 个HDF5文件")
    
    if len(hdf5_files) == 0:
        print("   错误: 未找到HDF5文件")
        return
    
    # 处理每个文件
    print(f"\n3. 生成点云...")
    success_count = 0
    
    for hdf5_path, rel_path, file in tqdm(hdf5_files, desc="总进度"):
        # Mask路径
        base_name = os.path.splitext(file)[0]
        mask_path = os.path.join(mask_dir, rel_path, f'{base_name}.npy')
        
        # 输出路径
        output_path = os.path.join(output_dir, rel_path, file)
        
        # 处理
        success = process_single_file(
            hdf5_path, mask_path, output_path,
            K, depth_scale, 
            num_points=args.num_points,
            use_rgb=args.use_rgb,
            workspace=workspace
        )
        
        if success:
            success_count += 1
    
    print("\n" + "=" * 70)
    print(f"✅ 点云生成完成！")
    print("=" * 70)
    print(f"成功: {success_count}/{len(hdf5_files)}")
    print(f"输出目录: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
