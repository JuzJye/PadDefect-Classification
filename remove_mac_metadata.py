import os
from pathlib import Path

def clean_mac_metadata(root_dir="."):
    """
    递归删除目录下所有以 '._' 开头的 macOS 冗余元数据文件。
    """
    root = Path(root_dir).resolve()
    print(f"🔍 开始扫描目录: {root}")
    
    count = 0
    # 递归遍历所有文件
    for file_path in root.rglob("._*"):
        try:
            if file_path.is_file():
                # 获取相对路径方便打印
                relative_path = file_path.relative_to(root)
                print(f"🗑️  删除中: {relative_path}")
                file_path.unlink()
                count += 1
        except Exception as e:
            print(f"❌ 无法删除 {file_path}: {e}")

    print("-" * 30)
    if count > 0:
        print(f"✅ 清理完成！共删除 {count} 个 '._' 文件。")
    else:
        print("✨ 未发现 '._' 开头的冗余文件。")

if __name__ == "__main__":
    # 获取当前项目根目录
    project_root = os.getcwd()
    
    # 二次确认，防止误操作
    confirm = input(f"即将清理目录 {project_root} 下所有 '._' 文件，是否继续？(y/n): ")
    if confirm.lower() == 'y':
        clean_mac_metadata(project_root)
    else:
        print("🚫 操作已取消。")
