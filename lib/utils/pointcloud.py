#!/usr/bin/env python3
"""
点云处理工具库

包含点云生成、采样、变换等核心功能
基于VideoPolicy的实现，进行了模块化和优化
"""

import numpy as np
import torch
import pytorch3d.ops as torch3d_ops


def depth_mask_to_pointcloud(depth, mask, K, depth_scale=1000.0):
    """
    从深度图和mask生成3D点云（针孔相机模型）
    
    Args:
        depth: (H, W) 深度图，单位毫米
        mask: (H, W) 二值mask（0或255）
        K: (3, 3) 相机内参矩阵
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        depth_scale: 深度缩放因子（毫米转米）
    
    Returns:
        xyz: (N, 3) 点云，单位米
        
    Reference:
        VideoPolicy/robot_data/scripts4_convert_to_training_data/2_adapt_dp3.py
    """
    h, w = depth.shape
    assert depth.shape == mask.shape, "Depth和Mask形状必须相同"
    
    # 创建像素网格
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    
    # 提取相机参数
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    
    # ⭐ 关键：使用mask过滤，只保留目标物体的点
    valid = mask.astype(bool)
    
    # 深度值（毫米转米）
    z = depth[valid] / depth_scale
    
    if len(z) == 0:
        # 如果没有有效点，返回空点云
        return np.empty((0, 3), dtype=np.float32)
    
    # 针孔相机模型投影
    # x = (u - cx) * z / fx
    # y = (v - cy) * z / fy
    x = (u[valid] - cx) * z / fx
    y = (v[valid] - cy) * z / fy
    
    # 组合xyz
    xyz = np.stack((x, y, z), axis=-1).astype(np.float32)
    
    return xyz


def add_rgb_to_pointcloud(xyz, rgb_image, depth, mask, K):
    """
    为点云添加RGB颜色
    
    Args:
        xyz: (N, 3) 点云坐标
        rgb_image: (H, W, 3) RGB图像
        depth: (H, W) 深度图
        mask: (H, W) mask
        K: (3, 3) 相机内参
    
    Returns:
        xyzrgb: (N, 6) 带RGB的点云
    """
    if len(xyz) == 0:
        return np.empty((0, 6), dtype=np.float32)
    
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = mask.astype(bool)
    
    # 提取对应像素的RGB值
    r = rgb_image[valid, 0]
    g = rgb_image[valid, 1]
    b = rgb_image[valid, 2]
    
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    
    # 确保xyz和rgb长度一致
    assert len(xyz) == len(rgb), "xyz和rgb数量不匹配"
    
    # 合并
    xyzrgb = np.concatenate([xyz, rgb], axis=-1)
    
    return xyzrgb


def farthest_point_sampling(points, num_points=1024, use_cuda=True):
    """
    最远点采样（Farthest Point Sampling, FPS）
    
    均匀采样点云到固定数量
    
    Args:
        points: (N, D) 输入点云，D=3 (xyz) 或 D=6 (xyzrgb)
        num_points: 目标点数
        use_cuda: 是否使用CUDA加速
    
    Returns:
        sampled_points: (num_points, D) 采样后的点云
        
    Reference:
        VideoPolicy使用pytorch3d的sample_farthest_points
    """
    n = len(points)
    d = points.shape[1] if len(points.shape) > 1 else 3
    
    # 处理边界情况
    if n == 0:
        return np.zeros((num_points, d), dtype=np.float32)
    
    if n <= num_points:
        # 不够就填充零
        padding = np.zeros((num_points - n, d), dtype=np.float32)
        return np.concatenate([points, padding], axis=0).astype(np.float32)
    
    # 使用pytorch3d的FPS
    if use_cuda and torch.cuda.is_available():
        points_tensor = torch.from_numpy(points[:, :3]).float().cuda()
        points_tensor = points_tensor.unsqueeze(0)  # (1, N, 3)
        
        # 采样
        _, indices = torch3d_ops.sample_farthest_points(
            points=points_tensor, 
            K=num_points
        )
        
        indices = indices.squeeze(0).cpu().numpy()
    else:
        # Fallback: 随机采样
        indices = np.random.choice(n, num_points, replace=False)
    
    sampled_points = points[indices].astype(np.float32)
    
    return sampled_points


def random_sampling(points, num_points=1024):
    """
    随机采样（Fallback方案）
    
    Args:
        points: (N, D) 输入点云
        num_points: 目标点数
    
    Returns:
        sampled_points: (num_points, D) 采样后的点云
    """
    n = len(points)
    d = points.shape[1] if len(points.shape) > 1 else 3
    
    if n == 0:
        return np.zeros((num_points, d), dtype=np.float32)
    
    if n <= num_points:
        padding = np.zeros((num_points - n, d), dtype=np.float32)
        return np.concatenate([points, padding], axis=0).astype(np.float32)
    
    indices = np.random.choice(n, num_points, replace=False)
    return points[indices].astype(np.float32)


def filter_pointcloud_by_workspace(xyz, workspace_limits):
    """
    根据工作空间范围过滤点云
    
    Args:
        xyz: (N, 3) or (N, 6) 点云
        workspace_limits: dict with 'x_range', 'y_range', 'z_range'
    
    Returns:
        filtered_xyz: 过滤后的点云
    """
    x_min, x_max = workspace_limits['x_range']
    y_min, y_max = workspace_limits['y_range']
    z_min, z_max = workspace_limits['z_range']
    
    valid = (
        (xyz[:, 0] >= x_min) & (xyz[:, 0] <= x_max) &
        (xyz[:, 1] >= y_min) & (xyz[:, 1] <= y_max) &
        (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max)
    )
    
    return xyz[valid]


def visualize_pointcloud(xyz, rgb=None, save_path=None):
    """
    可视化点云（使用Open3D）
    
    Args:
        xyz: (N, 3) 点云坐标
        rgb: (N, 3) RGB颜色（可选，0-255）
        save_path: 保存路径（可选）
    """
    try:
        import open3d as o3d
    except ImportError:
        print("Open3D未安装，跳过可视化")
        return
    
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    
    if rgb is not None:
        pcd.colors = o3d.utility.Vector3dVector(rgb / 255.0)
    
    if save_path:
        o3d.io.write_point_cloud(save_path, pcd)
    else:
        o3d.visualization.draw_geometries([pcd])
