#!/usr/bin/env python3
"""
Young_VideoPolicy - Step 5: HDF5转Zarr格式

将HDF5数据转换为高效的Zarr存储格式，用于DP3训练

输入:
    - data/processed/dp3_format/*.hdf5 (包含point_cloud的数据)

输出:
    - data/processed/zarr/*.zarr (Zarr格式训练数据)

参考: VideoPolicy/robot_data/scripts4_convert_to_training_data/3_hdf5_to_zarr.py
"""

import os
import sys
import h5py
import zarr
import numpy as np
from tqdm import tqdm


def hdf5_to_zarr(input_dir, output_path, max_episodes=None):
    """
    将多个HDF5文件合并转换为单个Zarr文件
    
    Args:
        input_dir: 输入HDF5目录
        output_path: 输出Zarr路径
        max_episodes: 最大episode数量（用于测试）
    """
    # 收集所有HDF5文件
    hdf5_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in sorted(files):
            if file.endswith('.hdf5'):
                hdf5_files.append(os.path.join(root, file))
    
    if max_episodes:
        hdf5_files = hdf5_files[:max_episodes]
    
    print(f"找到 {len(hdf5_files)} 个HDF5文件")
    
    # 收集所有数据
    all_pc = []
    all_state = []
    all_action = []
    episode_ends = []
    total_count = 0
    
    for hdf5_path in tqdm(hdf5_files, desc="读取HDF5"):
        with h5py.File(hdf5_path, 'r') as f:
            pc = f['top_camera_pc'][:]     # (T, N, 6)
            state = f['state'][:]           # (T, D_state)
            action = f['action'][:]         # (T, D_action)
            
            all_pc.append(pc)
            all_state.append(state)
            all_action.append(action)
            
            total_count += len(pc)
            episode_ends.append(total_count)
    
    # 合并数据
    if len(all_pc) == 0:
        print("\n❌ 错误: 没有找到任何有效数据！")
        print("请检查：")
        print("  1. data/processed/dp3_format/ 目录中是否有HDF5文件")
        print("  2. 点云生成步骤是否成功")
        return
    
    all_pc = np.concatenate(all_pc, axis=0)
    all_state = np.concatenate(all_state, axis=0)
    all_action = np.concatenate(all_action, axis=0)
    episode_ends = np.array(episode_ends)
    
    print(f"\n总帧数: {total_count}")
    print(f"Episodes: {len(episode_ends)}")
    print(f"Point cloud: {all_pc.shape}")
    print(f"State: {all_state.shape}")
    print(f"Action: {all_action.shape}")
    
    # 保存为Zarr
    print(f"\n保存Zarr文件...")
    
    if os.path.exists(output_path):
        import shutil
        shutil.rmtree(output_path)
    
    root = zarr.group(output_path)
    data_group = root.create_group('data')
    meta_group = root.create_group('meta')
    
    compressor = zarr.Blosc(cname='zstd', clevel=3, shuffle=1)
    
    # 保存数据
    data_group.create_dataset(
        'point_cloud',
        data=all_pc,
        chunks=(100, all_pc.shape[1], all_pc.shape[2]),
        dtype='float32',
        compressor=compressor
    )
    
    data_group.create_dataset(
        'state',
        data=all_state,
        chunks=(100, all_state.shape[1]),
        dtype='float32',
        compressor=compressor
    )
    
    data_group.create_dataset(
        'action',
        data=all_action,
        chunks=(100, all_action.shape[1]),
        dtype='float32',
        compressor=compressor
    )
    
    # 保存meta
    meta_group.create_dataset(
        'episode_ends',
        data=episode_ends,
        chunks=(100,),
        dtype='int64',
        compressor=compressor
    )
    
    print(f"✅ Zarr文件已保存: {output_path}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="HDF5转Zarr")
    parser.add_argument('--input_dir', type=str,
                       default='../../data/processed/dp3_format',
                       help='输入HDF5目录')
    parser.add_argument('--output', type=str,
                       default='../../data/processed/zarr/training_data.zarr',
                       help='输出Zarr文件')
    parser.add_argument('--max_episodes', type=int, default=None,
                       help='最大episode数（测试用）')
    
    args = parser.parse_args()
    
    # 转为绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(script_dir, args.input_dir)
    output_path = os.path.join(script_dir, args.output)
    
    print("=" * 70)
    print("Young_VideoPolicy - Step 5: HDF5转Zarr")
    print("=" * 70)
    
    hdf5_to_zarr(input_dir, output_path, args.max_episodes)
    
    print("\n" + "=" * 70)
    print("✅ 转换完成！")
    print("=" * 70)


if __name__ == '__main__':
    main()
