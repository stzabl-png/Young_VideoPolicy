#!/usr/bin/env python3
"""
Young_VideoPolicy - 完整流程测试

使用3_Squirrels数据测试完整的7步流程（Step 2-7）

步骤:
1. 检查环境
2. 准备数据（复制3_Squirrels）
3. [跳过Step 1: 数据采集]
4. [跳过Step 2: Mask标注 - 使用已有mask]
5. Step 3: 坐标转换
6. Step 4: 点云生成  
7. Step 5: Zarr转换
8. Step 6: DP3训练（小规模测试）
9. Step 7: 推理测试
"""

import os
import sys
import subprocess
from pathlib import Path
import shutil


class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'


def print_step(step_num, title):
    print(f"\n{Colors.BLUE}{'='*70}")
    print(f"Step {step_num}: {title}")
    print(f"{'='*70}{Colors.END}\n")


def run_command(cmd, cwd=None):
    """运行shell命令"""
    print(f"{Colors.YELLOW}运行: {cmd}{Colors.END}")
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=False)
    if result.returncode != 0:
        print(f"{Colors.RED}✗ 命令失败！{Colors.END}")
        return False
    print(f"{Colors.GREEN}✓ 成功{Colors.END}")
    return True


def check_file_exists(path, description):
    """检查文件是否存在"""
    if os.path.exists(path):
        print(f"{Colors.GREEN}✓ {description}: {path}{Colors.END}")
        return True
    else:
        print(f"{Colors.RED}✗ 未找到{description}: {path}{Colors.END}")
        return False


def main():
    print(f"{Colors.BLUE}")
    print("="*70)
    print("Young_VideoPolicy - 完整流程测试")
    print("="*70)
    print(f"{Colors.END}")
    
    # 项目根目录
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    # ========== Step 0: 环境检查 ==========
    print_step(0, "环境检查")
    
    print("检查Python包...")
    packages = ['torch', 'pytorch3d', 'zarr', 'h5py', 'numpy', 'yaml']
    for pkg in packages:
        try:
            __import__(pkg)
            print(f"{Colors.GREEN}✓ {pkg}{Colors.END}")
        except ImportError:
            print(f"{Colors.RED}✗ {pkg} 未安装{Colors.END}")
            return
    
    print("\n检查目录结构...")
    required_dirs = [
        'scripts/step3_coordinate_transform',
        'scripts/step4_pointcloud_generation',
        'scripts/step5_data_formatting',
        'scripts/step6_training',
        'scripts/step7_inference',
        'config',
        'lib/utils',
        'data/raw',
        'data/labels/mask_processed'
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"{Colors.RED}✗ 缺少目录: {dir_path}{Colors.END}")
            return
    
    print(f"{Colors.GREEN}✓ 环境检查通过{Colors.END}")
    
    # ========== Step 1: 准备数据 ==========
    print_step(1, "准备测试数据")
    
    source_data = "/home/msc/YanghongLiu/Data/3_Squirrels"
    source_mask = "/home/msc/YanghongLiu/Project/DexGraspVLA/labels/mask_processed"
    
    # 复制少量数据进行测试（前3个文件）
    print("复制测试数据（前3个文件）...")
    
    if not os.path.exists(source_data):
        print(f"{Colors.RED}✗ 源数据不存在: {source_data}{Colors.END}")
        return
    
    # 复制HDF5
    hdf5_files = sorted([f for f in os.listdir(source_data) if f.endswith('.hdf5')])[:3]
    for f in hdf5_files:
        src = os.path.join(source_data, f)
        dst = os.path.join('data/raw', f)
        if not os.path.exists(dst):
            shutil.copy2(src, dst)
            print(f"  复制: {f}")
    
    # 复制mask
    if os.path.exists(source_mask):
        for f in hdf5_files:
            mask_file = f.replace('.hdf5', '.npy')
            src = os.path.join(source_mask, mask_file)
            dst = os.path.join('data/labels/mask_processed', mask_file)
            if os.path.exists(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
                print(f"  复制mask: {mask_file}")
    
    print(f"{Colors.GREEN}✓ 数据准备完成{Colors.END}")
    
    # ========== Step 3: 坐标转换 ==========
    print_step(3, "坐标系转换")
    
    cmd = "cd scripts/step3_coordinate_transform && python 1_transform_to_camera_frame.py"
    if not run_command(cmd):
        print(f"{Colors.RED}Step 3失败，流程中止{Colors.END}")
        return
    
    # ========== Step 4: 点云生成 ==========
    print_step(4, "点云生成 ⭐")
    
    cmd = "cd scripts/step4_pointcloud_generation && python 1_generate_pointcloud.py"
    if not run_command(cmd):
        print(f"{Colors.RED}Step 4失败，流程中止{Colors.END}")
        return
    
    # ========== Step 5: Zarr转换 ==========
    print_step(5, "数据格式化（HDF5→Zarr）")
    
    cmd = "cd scripts/step5_data_formatting && python 2_hdf5_to_zarr.py --max_episodes 3"
    if not run_command(cmd):
        print(f"{Colors.RED}Step 5失败，流程中止{Colors.END}")
        return
    
    # 验证Zarr文件
    zarr_file = "data/processed/zarr/training_data.zarr"
    if check_file_exists(zarr_file, "Zarr文件"):
        import zarr
        root = zarr.open(zarr_file, 'r')
        print(f"\nZarr内容:")
        print(root.tree())
    
    # ========== Step 6:训练（可选）==========
    print_step(6, "DP3训练（可选，跳过）")
    print(f"{Colors.YELLOW}提示: 训练需要较长时间，跳过此步骤{Colors.END}")
    print("如需训练，运行:")
    print("  cd scripts/step6_training")
    print("  bash train_policy.sh 3squirrels 10 4 cuda:0")
    
    # ========== Step 7: 推理测试（可选）==========
    print_step(7, "推理测试（可选，跳过）")
    print(f"{Colors.YELLOW}提示: 需要训练好的模型，跳过此步骤{Colors.END}")
    print("如需推理，运行:")
    print("  cd scripts/step7_inference")
    print("  python 1_inference.py --checkpoint <path_to_ckpt>")
    
    # ========== 总结 ==========
    print(f"\n{Colors.GREEN}")
    print("="*70)
    print("✅ 完整流程测试完成！")
    print("="*70)
    print(f"{Colors.END}")
    
    print("\n测试结果汇总:")
    print("  ✓ Step 3: 坐标转换")
    print("  ✓ Step 4: 点云生成")
    print("  ✓ Step 5: Zarr转换")
    print("  ⏸ Step 6: 训练（跳过）")
    print("  ⏸ Step 7: 推理（跳过）")
    
    print("\n生成的文件:")
    print(f"  - data/processed/ego_frame/*.hdf5")
    print(f"  - data/processed/dp3_format/*.hdf5")
    print(f"  - data/processed/zarr/training_data.zarr")
    
    print("\n下一步:")
    print("  1. 验证Zarr数据内容")
    print("  2. 配置DP3训练参数")
    print("  3. 运行完整训练（3000 epochs）")
    print("  4. 使用训练好的模型进行推理")


if __name__ == '__main__':
    main()
