# PointCloud to STL Converter

这是一个使用Python和PyQt5开发的点云文件转STL网格文件的软件，支持多种点云格式输入。

## 项目结构

```
ply2stl/
├── src/
│   └── main.py           # 主程序入口
├── venv/                 # 虚拟环境
├── README.md             # 项目说明
├── ply2stl.code-workspace # VS Code工作区文件
├── requirements.txt      # Python依赖
└── run_app.bat           # 运行脚本
```

## 依赖库

- Python 3.8+
- PyQt5 (GUI框架)
- NumPy (数值计算)
- Open3D (点云处理)
- plyfile (PLY文件处理)

## 构建和运行

1. 确保已安装Python 3.8或更高版本
2. 运行 `main.py` 启动应用程序

## 功能特性

- 图形用户界面，操作简便
- 支持多种点云文件格式输入（.ply、.pcd、.xyz、.xyzrgb、.pts、.obj）
- 支持STL格式输出
- 三种重建算法可选：Poisson、Ball Pivoting、Alpha Shape
- 可调整转换参数（下采样距离、法线估计半径）
- 实时进度显示
- 详细的日志记录功能

## 使用说明

1. 点击 "Browse..." 按钮选择输入点云文件
2. 选择输出STL文件路径（默认与输入文件同名）
3. 调整转换参数
4. 选择重建算法
5. 点击 "Convert to STL" 按钮开始转换
6. 查看转换进度和日志信息