#!/usr/bin/env python3
"""
Young_VideoPolicy - Step 3: 坐标系转换

将机器人base坐标系转换为相机ego坐标系

输入:
    - data/raw/*.hdf5 (原始数据，base坐标系)
    - config/camera_params.yaml (base2cam变换矩阵)

输出:
    - data/processed/ego_frame/*.hdf5 (相机坐标系)

参考: VideoPolicy/robot_data/scripts4_convert_to_training_data/1_transform_frame_realman2hawor_dex.py
"""

import os
import sys
import h5py
import numpy as np
import yaml
from tqdm import tqdm

# 添加lib到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
from lib.utils.transformation import transform_realman2hawor, get_inverse_transformation


def load_base2cam(config_path):
    """加载base2cam变换矩阵"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    base2cam = np.array(config['extrinsics']['base2cam'])
    return base2cam


def transform_file(input_path, output_path, base2cam):
    """
    转换单个HDF5文件的坐标系
    
    Args:
        input_path: 输入HDF5路径
        output_path: 输出HDF5路径
        base2cam: (4, 4) 变换矩阵
    """
    # 计算cam2base（逆矩阵）
    cam2base = get_inverse_transformation(base2cam)
    coord_transform = cam2base
    
    with h5py.File(input_path, 'r') as f_in:
        state = f_in['state'][:]     # (T, 13): 7维姿态 + 6维手指
        action = f_in['action'][:]   # (T, 13)
        
        # 转换state和action的前7维（手臂姿态）
        for i in range(len(state)):
            state[i, :7] = transform_realman2hawor(state[i, :7], coord_transform)
            action[i, :7] = transform_realman2hawor(action[i, :7], coord_transform)
        
        # 创建输出文件
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with h5py.File(output_path, 'w') as f_out:
            # 复制所有数据
            for key in f_in.keys():
                if key not in ['state', 'action']:
                    f_in.copy(key, f_out)
            
            # 保存转换后的state和action
            f_out.create_dataset('state', data=state)
            f_out.create_dataset('action', data=action)


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="坐标系转换")
    parser.add_argument('--input_dir', type=str,
                       default='../../data/raw',
                       help='输入HDF5目录（base坐标系）')
    parser.add_argument('--output_dir', type=str,
                       default='../../data/processed/ego_frame',
                       help='输出目录（相机坐标系）')
    parser.add_argument('--config', type=str,
                       default='../../config/camera_params.yaml',
                       help='相机参数配置')
    
    args = parser.parse_args()
    
    # 转为绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, args.input_dir)
    output_dir = os.path.join(script_dir, args.output_dir)
    config_path = os.path.join(script_dir, args.config)
    
    print("=" * 70)
    print("Young_VideoPolicy - Step 3: 坐标系转换")
    print("=" * 70)
    
    # 加载变换矩阵
    print("\n1. 加载base2cam变换矩阵...")
    base2cam = load_base2cam(config_path)
    print(f"   base2cam:\n{base2cam}")
    
    # 查找所有HDF5文件
    print(f"\n2. 扫描输入文件...")
    hdf5_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in sorted(files):
            if file.endswith('.hdf5'):
                input_path = os.path.join(root, file)
                rel_path = os.path.relpath(root, input_dir)
                hdf5_files.append((input_path, rel_path, file))
    
    print(f"   找到 {len(hdf5_files)} 个HDF5文件")
    
    # 转换每个文件
    print(f"\n3. 转换坐标系...")
    for input_path, rel_path, file in tqdm(hdf5_files):
        output_path = os.path.join(output_dir, rel_path, file)
        transform_file(input_path, output_path, base2cam)
    
    print("\n" + "=" * 70)
    print("✅ 坐标系转换完成！")
    print("=" * 70)
    print(f"输出目录: {output_dir}")
    print("=" * 70)


if __name__ == '__main__':
    main()
