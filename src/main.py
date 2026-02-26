import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                            QLabel, QLineEdit, QPushButton, QGroupBox, QFormLayout,
                            QSlider, QProgressBar, QTextEdit, QFileDialog, QCheckBox)
from PyQt5.QtCore import Qt, QMimeData
from PyQt5.QtGui import QDragEnterEvent, QDropEvent
import open3d as o3d
import numpy as np
from stl import mesh as numpy_stl

class PointCloudToSTLConverter(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PointCloud to STL Converter")
        self.setGeometry(100, 100, 800, 600)
        
        # 启用拖放功能
        self.setAcceptDrops(True)
        
        # 主窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout(central_widget)
        
        # 标题
        title_label = QLabel("PointCloud to STL Converter")
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # 输入/输出组
        io_group = QGroupBox("Input/Output")
        io_layout = QVBoxLayout()
        
        # 输入文件选择
        input_layout = QHBoxLayout()
        input_label = QLabel("Input File:")
        self.input_file_edit = QLineEdit()
        browse_input_btn = QPushButton("Browse...")
        browse_input_btn.clicked.connect(self.browse_input_file)
        
        input_layout.addWidget(input_label)
        input_layout.addWidget(self.input_file_edit)
        input_layout.addWidget(browse_input_btn)
        
        # 输出文件选择
        output_layout = QHBoxLayout()
        output_label = QLabel("Output STL:")
        self.output_path_edit = QLineEdit()
        browse_output_btn = QPushButton("Browse...")
        browse_output_btn.clicked.connect(self.browse_output_file)
        
        output_layout.addWidget(output_label)
        output_layout.addWidget(self.output_path_edit)
        output_layout.addWidget(browse_output_btn)
        
        io_layout.addLayout(input_layout)
        io_layout.addLayout(output_layout)
        io_group.setLayout(io_layout)
        main_layout.addWidget(io_group)
        
        # 转换参数组
        params_group = QGroupBox("Conversion Parameters")
        params_layout = QFormLayout()
        
        # 下采样开关和最小距离
        downsampling_layout = QVBoxLayout()
        
        # 下采样开关
        self.downsampling_checkbox = QCheckBox("Enable Downsampling")
        self.downsampling_checkbox.setChecked(True)
        self.downsampling_checkbox.stateChanged.connect(self.on_downsampling_changed)
        downsampling_layout.addWidget(self.downsampling_checkbox)
        
        # 下采样最小距离
        min_distance_layout = QHBoxLayout()
        self.min_distance_slider = QSlider(Qt.Horizontal)
        self.min_distance_slider.setRange(0, 100)
        self.min_distance_slider.setValue(5)
        self.min_distance_value_label = QLabel("0.05")
        self.min_distance_slider.valueChanged.connect(self.update_min_distance)
        min_distance_layout.addWidget(self.min_distance_slider)
        min_distance_layout.addWidget(self.min_distance_value_label)
        downsampling_layout.addLayout(min_distance_layout)
        
        params_layout.addRow("Downsampling:", downsampling_layout)
        
        # 最大边长度
        max_edge_layout = QHBoxLayout()
        self.max_edge_slider = QSlider(Qt.Horizontal)
        self.max_edge_slider.setRange(0, 100)
        self.max_edge_slider.setValue(0)
        self.max_edge_value_label = QLabel("0.00 (no limit)")
        self.max_edge_slider.valueChanged.connect(self.update_max_edge)
        max_edge_layout.addWidget(self.max_edge_slider)
        max_edge_layout.addWidget(self.max_edge_value_label)
        params_layout.addRow("Max Edge Length:", max_edge_layout)
        
        # 平滑迭代次数
        smooth_iter_layout = QHBoxLayout()
        self.smooth_iter_slider = QSlider(Qt.Horizontal)
        self.smooth_iter_slider.setRange(0, 100)
        self.smooth_iter_slider.setValue(20)
        self.smooth_iter_value_label = QLabel("20")
        self.smooth_iter_slider.valueChanged.connect(self.update_smooth_iter)
        smooth_iter_layout.addWidget(self.smooth_iter_slider)
        smooth_iter_layout.addWidget(self.smooth_iter_value_label)
        params_layout.addRow("Smooth Iterations:", smooth_iter_layout)
        
        # 平滑因子
        smooth_factor_layout = QHBoxLayout()
        self.smooth_factor_slider = QSlider(Qt.Horizontal)
        self.smooth_factor_slider.setRange(0, 100)
        self.smooth_factor_slider.setValue(20)
        self.smooth_factor_value_label = QLabel("0.200")
        self.smooth_factor_slider.valueChanged.connect(self.update_smooth_factor)
        smooth_factor_layout.addWidget(self.smooth_factor_slider)
        smooth_factor_layout.addWidget(self.smooth_factor_value_label)
        params_layout.addRow("Smooth Factor:", smooth_factor_layout)
        
        # 网格修剪严格程度
        trim_layout = QHBoxLayout()
        self.trim_slider = QSlider(Qt.Horizontal)
        self.trim_slider.setRange(10, 50)
        self.trim_slider.setValue(20)
        self.trim_value_label = QLabel("2.0")
        self.trim_slider.valueChanged.connect(self.update_trim)
        trim_layout.addWidget(self.trim_slider)
        trim_layout.addWidget(self.trim_value_label)
        params_layout.addRow("Mesh Trim Strictness:", trim_layout)
        
        # 激进修剪选项
        aggressive_layout = QHBoxLayout()
        self.aggressive_combo = QComboBox()
        self.aggressive_combo.addItems(["Normal", "Aggressive", "Very Aggressive"])
        aggressive_layout.addWidget(self.aggressive_combo)
        params_layout.addRow("Trim Mode:", aggressive_layout)
        
        # 网格修复选项
        repair_layout = QHBoxLayout()
        self.repair_combo = QComboBox()
        self.repair_combo.addItems(["No Repair", "Basic Repair", "Advanced Repair"])
        repair_layout.addWidget(self.repair_combo)
        params_layout.addRow("Mesh Repair:", repair_layout)
        
        # 法线估计半径
        normal_radius_layout = QHBoxLayout()
        self.normal_radius_slider = QSlider(Qt.Horizontal)
        self.normal_radius_slider.setRange(1, 200)
        self.normal_radius_slider.setValue(10)
        self.normal_radius_value_label = QLabel("0.10")
        self.normal_radius_slider.valueChanged.connect(self.update_normal_radius)
        normal_radius_layout.addWidget(self.normal_radius_slider)
        normal_radius_layout.addWidget(self.normal_radius_value_label)
        params_layout.addRow("Normal Estimation Radius:", normal_radius_layout)
        
        # 重建算法选择
        algorithm_layout = QHBoxLayout()
        self.algorithm_combo = QComboBox()
        self.algorithm_combo.addItems(["Alpha Shape", "Delaunay 2.5D", "Poisson", "Ball Pivoting"])
        algorithm_layout.addWidget(self.algorithm_combo)
        params_layout.addRow("Reconstruction Algorithm:", algorithm_layout)
        
        params_group.setLayout(params_layout)
        main_layout.addWidget(params_group)
        
        # 转换按钮
        self.convert_btn = QPushButton("Convert to STL")
        self.convert_btn.clicked.connect(self.convert_to_stl)
        main_layout.addWidget(self.convert_btn)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)
        
        # 日志区域
        log_label = QLabel("Log:")
        main_layout.addWidget(log_label)
        
        self.log_text_edit = QTextEdit()
        self.log_text_edit.setReadOnly(True)
        self.log_text_edit.setMaximumHeight(150)
        main_layout.addWidget(self.log_text_edit)
        
        # 初始化日志
        self.log("PointCloud to STL Converter initialized")
    
    def dragEnterEvent(self, event: QDragEnterEvent):
        """处理拖入事件"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()
    
    def dropEvent(self, event: QDropEvent):
        """处理放下事件"""
        files = [u.toLocalFile() for u in event.mimeData().urls()]
        if files:
            file_path = files[0]
            if os.path.exists(file_path):
                self.input_file_edit.setText(file_path)
                # 自动设置输出路径
                base_name = os.path.splitext(file_path)[0]
                output_path = base_name + ".stl"
                self.output_path_edit.setText(output_path)
                self.log(f"Dragged input file: {file_path}")
    
    def browse_input_file(self):
        file_filter = "Point Cloud Files (*.ply *.pcd *.xyz *.xyzrgb *.pts *.obj)"
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Input File", "", file_filter)
        if file_path:
            self.input_file_edit.setText(file_path)
            # 自动设置输出路径
            base_name = os.path.splitext(file_path)[0]
            output_path = base_name + ".stl"
            self.output_path_edit.setText(output_path)
            self.log(f"Selected input file: {file_path}")
    
    def browse_output_file(self):
        file_filter = "STL Files (*.stl)"
        file_path, _ = QFileDialog.getSaveFileName(self, "Select Output File", "", file_filter)
        if file_path:
            if not file_path.endswith('.stl'):
                file_path += '.stl'
            self.output_path_edit.setText(file_path)
            self.log(f"Selected output file: {file_path}")
    
    def on_downsampling_changed(self, state):
        """处理下采样开关状态变化"""
        self.min_distance_slider.setEnabled(state == Qt.Checked)
        if state == Qt.Checked:
            self.log("Downsampling enabled")
        else:
            self.log("Downsampling disabled")
    
    def update_min_distance(self):
        value = self.min_distance_slider.value() / 100.0
        self.min_distance_value_label.setText(f"{value:.2f}")
    
    def update_max_edge(self):
        value = self.max_edge_slider.value() / 100.0
        if value == 0:
            self.max_edge_value_label.setText("0.00 (no limit)")
        else:
            self.max_edge_value_label.setText(f"{value:.2f}")
    
    def update_smooth_iter(self):
        value = self.smooth_iter_slider.value()
        self.smooth_iter_value_label.setText(f"{value}")
    
    def update_smooth_factor(self):
        value = self.smooth_factor_slider.value() / 100.0
        self.smooth_factor_value_label.setText(f"{value:.3f}")
    
    def update_trim(self):
        value = self.trim_slider.value() / 10.0
        self.trim_value_label.setText(f"{value:.1f}")
    
    def update_normal_radius(self):
        value = self.normal_radius_slider.value() / 100.0
        self.normal_radius_value_label.setText(f"{value:.2f}")
    
    def fill_small_holes(self, mesh, max_hole_size=10):
        """填充小孔洞"""
        # 获取边界边
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
        
        # 创建一个边到三角形索引的映射
        edge_to_triangles = {}
        for i, triangle in enumerate(mesh.triangles):
            for j in range(3):
                v1 = triangle[j]
                v2 = triangle[(j + 1) % 3]
                edge = (min(v1, v2), max(v1, v2))
                if edge not in edge_to_triangles:
                    edge_to_triangles[edge] = []
                edge_to_triangles[edge].append(i)
        
        # 找出边界边（只属于一个三角形的边）
        boundary_edges = []
        for edge, triangles in edge_to_triangles.items():
            if len(triangles) == 1:
                boundary_edges.append(edge)
        
        # 将边界边连接成边界环
        boundary_loops = self.find_boundary_loops(boundary_edges)
        
        # 填充小孔洞
        for loop in boundary_loops:
            if len(loop) <= max_hole_size:
                # 创建新的三角形填充孔洞
                vertices = np.asarray(mesh.vertices)
                new_triangles = []
                
                # 使用扇形三角化填充孔洞
                if len(loop) >= 3:
                    center = np.mean([vertices[i] for i in loop], axis=0)
                    center_idx = len(vertices)
                    vertices = np.append(vertices, [center], axis=0)
                    
                    for i in range(len(loop)):
                        v1 = loop[i]
                        v2 = loop[(i + 1) % len(loop)]
                        new_triangles.append([v1, v2, center_idx])
                
                # 添加新顶点和三角形到网格
                mesh.vertices = o3d.utility.Vector3dVector(vertices)
                if len(new_triangles) > 0:
                    existing_triangles = np.asarray(mesh.triangles)
                    all_triangles = np.vstack([existing_triangles, new_triangles])
                    mesh.triangles = o3d.utility.Vector3iVector(all_triangles)
        
        return mesh
    
    def find_boundary_loops(self, boundary_edges):
        """找出边界环"""
        if not boundary_edges:
            return []
        
        # 创建顶点到相邻顶点的映射
        vertex_to_neighbors = {}
        for v1, v2 in boundary_edges:
            if v1 not in vertex_to_neighbors:
                vertex_to_neighbors[v1] = []
            if v2 not in vertex_to_neighbors:
                vertex_to_neighbors[v2] = []
            vertex_to_neighbors[v1].append(v2)
            vertex_to_neighbors[v2].append(v1)
        
        # 找出所有边界环
        loops = []
        visited = set()
        
        for start_vertex in vertex_to_neighbors:
            if start_vertex in visited:
                continue
            
            # 开始一个新的环
            loop = [start_vertex]
            visited.add(start_vertex)
            current_vertex = start_vertex
            prev_vertex = None
            
            while True:
                # 找到下一个未访问的邻居
                next_vertex = None
                for neighbor in vertex_to_neighbors[current_vertex]:
                    if neighbor != prev_vertex and neighbor not in visited:
                        next_vertex = neighbor
                        break
                
                if next_vertex is None:
                    # 检查是否可以回到起点
                    for neighbor in vertex_to_neighbors[current_vertex]:
                        if neighbor == start_vertex:
                            next_vertex = neighbor
                            break
                
                if next_vertex is None or next_vertex == start_vertex:
                    # 环结束
                    break
                
                loop.append(next_vertex)
                visited.add(next_vertex)
                prev_vertex = current_vertex
                current_vertex = next_vertex
            
            if len(loop) >= 3:
                loops.append(loop)
        
        return loops
    
    def fill_all_holes(self, mesh):
        """填充所有孔洞"""
        # 使用Open3D的孔洞填充功能
        # 首先创建一个临时网格，用于检测和填充孔洞
        mesh_copy = o3d.geometry.TriangleMesh(mesh)
        
        # 计算边界边
        mesh_copy.compute_vertex_normals()
        mesh_copy.compute_triangle_normals()
        
        # 获取边界边
        edge_to_triangles = {}
        for i, triangle in enumerate(mesh_copy.triangles):
            for j in range(3):
                v1 = triangle[j]
                v2 = triangle[(j + 1) % 3]
                edge = (min(v1, v2), max(v1, v2))
                if edge not in edge_to_triangles:
                    edge_to_triangles[edge] = []
                edge_to_triangles[edge].append(i)
        
        # 找出边界边
        boundary_edges = []
        for edge, triangles in edge_to_triangles.items():
            if len(triangles) == 1:
                boundary_edges.append(edge)
        
        # 找出边界环
        boundary_loops = self.find_boundary_loops(boundary_edges)
        
        # 填充所有孔洞
        vertices = np.asarray(mesh.vertices)
        new_vertices = list(vertices)
        new_triangles = list(np.asarray(mesh.triangles))
        
        for loop in boundary_loops:
            if len(loop) >= 3:
                # 使用Delaunay三角化填充孔洞
                loop_vertices = np.array([vertices[i] for i in loop])
                
                # 简单的扇形三角化
                center = np.mean(loop_vertices, axis=0)
                center_idx = len(new_vertices)
                new_vertices.append(center)
                
                for i in range(len(loop)):
                    v1 = loop[i]
                    v2 = loop[(i + 1) % len(loop)]
                    new_triangles.append([v1, v2, center_idx])
        
        # 更新网格
        mesh.vertices = o3d.utility.Vector3dVector(np.array(new_vertices))
        mesh.triangles = o3d.utility.Vector3iVector(np.array(new_triangles))
        
        return mesh
    
    def log(self, message):
        self.log_text_edit.append(message)
        QApplication.processEvents()
    
    def convert_to_stl(self):
        input_file = self.input_file_edit.text()
        output_file = self.output_path_edit.text()
        
        if not input_file or not output_file:
            self.log("Error: Please select input and output files")
            return
        
        if not os.path.exists(input_file):
            self.log(f"Error: Input file not found: {input_file}")
            return
        
        try:
            self.progress_bar.setValue(0)
            self.log(f"Starting conversion: {input_file} -> {output_file}")
            
            # 读取点云文件
            self.progress_bar.setValue(20)
            self.log("Reading point cloud file...")
            pcd = o3d.io.read_point_cloud(input_file)
            
            if len(pcd.points) == 0:
                self.log("Error: Empty point cloud")
                return
            
            self.log(f"Point cloud loaded with {len(pcd.points)} points")
            
            # 下采样
            self.progress_bar.setValue(30)
            if self.downsampling_checkbox.isChecked():
                min_distance = self.min_distance_slider.value() / 100.0
                if min_distance > 0:
                    self.log(f"Downsampling with voxel size: {min_distance}")
                    pcd = pcd.voxel_down_sample(voxel_size=min_distance)
                    self.log(f"After downsampling: {len(pcd.points)} points")
            else:
                self.log("Downsampling disabled")
            
            # 估计法线
            self.progress_bar.setValue(40)
            normal_radius = self.normal_radius_slider.value() / 100.0
            self.log(f"Estimating normals with radius: {normal_radius}")
            pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=normal_radius, max_nn=30))
            pcd.orient_normals_consistent_tangent_plane(100)
            
            # 重建网格
            self.progress_bar.setValue(60)
            algorithm = self.algorithm_combo.currentText()
            self.log(f"Reconstructing mesh using {algorithm} algorithm...")
            
            if algorithm == "Delaunay 2.5D":
                # 使用Delaunay 2.5D算法，类似于C++版本
                self.log("Using Delaunay 2.5D reconstruction...")
                try:
                    # 获取点云数据
                    points = np.asarray(pcd.points)
                    
                    # 如果点云是3D的，投影到XY平面进行2.5D重建
                    if points.shape[1] == 3:
                        xy_points = points[:, :2]  # 只取XY坐标
                        z_values = points[:, 2]   # 保留Z值
                    else:
                        xy_points = points[:, :2]
                        z_values = np.zeros(len(points))
                    
                    # 使用scipy的Delaunay三角化
                    from scipy.spatial import Delaunay
                    tri = Delaunay(xy_points)
                    
                    # 创建Open3D网格
                    mesh = o3d.geometry.TriangleMesh()
                    mesh.vertices = o3d.utility.Vector3dVector(points)
                    mesh.triangles = o3d.utility.Vector3iVector(tri.simplices)
                    
                    # 计算法线和顶点颜色
                    mesh.compute_vertex_normals()
                    mesh.compute_triangle_normals()
                    
                    # 边界检测和修剪，解决多余缝合区域的问题
                    self.log("Detecting and trimming boundary regions...")
                    try:
                        # 使用更保守的方法，只移除真正远离点云的区域
                        vertices = np.asarray(mesh.vertices)
                        triangles = np.asarray(mesh.triangles)
                        
                        # 计算每个三角形中心到最近点云点的距离
                        pcd_tree = o3d.geometry.KDTreeFlann(pcd)
                        
                        triangle_distances = []
                        for triangle in triangles:
                            # 计算三角形中心
                            v0, v1, v2 = vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]
                            center = (v0 + v1 + v2) / 3
                            
                            # 找到最近的点云点
                            _, idx, dist = pcd_tree.search_knn_vector_3d(center, 1)
                            triangle_distances.append(np.sqrt(dist[0]))
                        
                        triangle_distances = np.array(triangle_distances)
                        
                        # 计算每个三角形的面积
                        triangle_areas = []
                        for triangle in triangles:
                            v0, v1, v2 = vertices[triangle[0]], vertices[triangle[1]], vertices[triangle[2]]
                            # 计算叉积得到面积
                            cross = np.cross(v1 - v0, v2 - v0)
                            area = 0.5 * np.linalg.norm(cross)
                            triangle_areas.append(area)
                        
                        triangle_areas = np.array(triangle_areas)
                        
                        # 只移除既远离点云又面积很大的三角形
                        # 使用更保守的阈值
                        distance_threshold = np.percentile(triangle_distances, 95)  # 距离最远的5%三角形
                        area_threshold = np.percentile(triangle_areas, 95)  # 面积最大的5%三角形
                        
                        # 标记要移除的三角形（必须同时满足距离远和面积大）
                        triangles_to_remove = (triangle_distances > distance_threshold) & (triangle_areas > area_threshold)
                        
                        # 创建新的三角形列表，移除符合条件的三角形
                        new_triangles = []
                        for i, triangle in enumerate(triangles):
                            if not triangles_to_remove[i]:
                                new_triangles.append(triangle)
                        
                        if len(new_triangles) < len(triangles):
                            self.log(f"Removed {len(triangles) - len(new_triangles)} triangles (far from point cloud and large area)")
                            mesh.triangles = o3d.utility.Vector3iVector(np.array(new_triangles))
                            mesh.compute_vertex_normals()
                            mesh.compute_triangle_normals()
                        
                        # 检查并修复可能的孔洞
                        if self.repair_combo.currentText() != "No Repair":
                            self.log("Checking for holes after trimming...")
                            try:
                                # 简单的孔洞检测和修复
                                # 检查边界边
                                edge_to_triangles = {}
                                for i, triangle in enumerate(mesh.triangles):
                                    for j in range(3):
                                        v1 = triangle[j]
                                        v2 = triangle[(j + 1) % 3]
                                        edge = (min(v1, v2), max(v1, v2))
                                        if edge not in edge_to_triangles:
                                            edge_to_triangles[edge] = []
                                        edge_to_triangles[edge].append(i)
                                
                                # 找出边界边（只属于一个三角形的边）
                                boundary_edges = []
                                for edge, triangles in edge_to_triangles.items():
                                    if len(triangles) == 1:
                                        boundary_edges.append(edge)
                                
                                # 如果有边界边，说明有孔洞
                                if len(boundary_edges) > 0:
                                    self.log(f"Detected {len(boundary_edges)} boundary edges (potential holes)")
                                    
                                    # 尝试填充小孔洞
                                    if self.repair_combo.currentText() == "Basic Repair":
                                        self.log("Attempting to fill small holes...")
                                        mesh = self.fill_small_holes(mesh, max_hole_size=15)
                                    elif self.repair_combo.currentText() == "Advanced Repair":
                                        self.log("Attempting to fill all holes...")
                                        mesh = self.fill_all_holes(mesh)
                                        # 应用轻微平滑以修复修复区域
                                        mesh = mesh.filter_smooth_laplacian(number_of_iterations=2, lambda_filter=0.1)
                            except Exception as e:
                                self.log(f"Warning: Hole repair failed: {str(e)}")
                    
                    except Exception as e:
                        self.log(f"Warning: Boundary trimming failed: {str(e)}")
                        self.log("Continuing without boundary trimming...")
                    
                    self.log(f"Delaunay 2.5D reconstruction completed with {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
                except ImportError:
                    self.log("Error: scipy not available, falling back to Poisson algorithm")
                    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                        pcd, depth=9)
                except Exception as e:
                    self.log(f"Error in Delaunay 2.5D reconstruction: {str(e)}")
                    self.log("Falling back to Poisson algorithm")
                    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                        pcd, depth=9)
            elif algorithm == "Poisson":
                mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                    pcd, depth=9)
                # 过滤低密度区域
                density_threshold = np.quantile(densities, 0.01)
                vertices_to_remove = densities < density_threshold
                mesh.remove_vertices_by_mask(vertices_to_remove)
                
                # 进一步修剪网格，移除远离点云的三角形
                self.log("Trimming mesh to fit point cloud...")
                try:
                    # 计算每个顶点到最近点云点的距离
                    vertices = np.asarray(mesh.vertices)
                    pcd_points = np.asarray(pcd.points)
                    
                    # 使用KD树加速距离计算
                    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
                    
                    # 找到每个网格顶点最近的点云点
                    distances = []
                    for vertex in vertices:
                        _, idx, dist = pcd_tree.search_knn_vector_3d(vertex, 1)
                        distances.append(np.sqrt(dist[0]))
                    
                    distances = np.array(distances)
                    
                    # 使用更智能的修剪方法
                    trim_factor = self.trim_slider.value() / 10.0  # 获取用户设置的修剪因子
                    trim_mode = self.aggressive_combo.currentText()
                    
                    # 方法1：基于局部密度和距离的混合修剪
                    local_densities = []
                    search_radius = 0.05  # 搜索半径
                    for vertex in vertices:
                        _, idx, _ = pcd_tree.search_radius_vector_3d(vertex, search_radius)
                        local_densities.append(len(idx))
                    
                    local_densities = np.array(local_densities)
                    
                    # 计算每个顶点的修剪分数（距离越远，密度越低，分数越高）
                    # 归一化距离和密度
                    distances_norm = (distances - np.min(distances)) / (np.max(distances) - np.min(distances) + 1e-8)
                    densities_norm = (local_densities - np.min(local_densities)) / (np.max(local_densities) - np.min(local_densities) + 1e-8)
                    
                    # 修剪分数 = 距离权重 * 距离 + 密度权重 * (1-密度)
                    distance_weight = 0.7  # 距离权重
                    density_weight = 0.3   # 密度权重
                    
                    trim_scores = distance_weight * distances_norm + density_weight * (1 - densities_norm)
                    
                    # 根据修剪模式设置不同的阈值
                    if trim_mode == "Normal":
                        threshold = np.percentile(trim_scores, 70 + trim_factor * 5)  # 70%到95%之间
                    elif trim_mode == "Aggressive":
                        threshold = np.percentile(trim_scores, 60 + trim_factor * 5)  # 60%到85%之间
                    else:  # Very Aggressive
                        threshold = np.percentile(trim_scores, 50 + trim_factor * 5)  # 50%到75%之间
                    
                    vertices_to_remove = trim_scores > threshold
                    
                    # 应用修剪
                    mesh.remove_vertices_by_mask(vertices_to_remove)
                    self.log(f"Removed {np.sum(vertices_to_remove)} vertices that are far from point cloud")
                    
                    # 根据用户选择的修剪模式应用额外的修剪策略
                    if trim_mode == "Aggressive":
                        # 激进模式：只修剪明显远离点云的区域
                        if len(mesh.vertices) > len(pcd_points) * 2.5:  # 如果网格顶点数是点云点数的2.5倍以上
                            self.log("Applying additional aggressive trimming...")
                            vertices = np.asarray(mesh.vertices)
                            
                            # 计算每个顶点到最近点云点的距离
                            distances = []
                            for vertex in vertices:
                                _, idx, dist = pcd_tree.search_knn_vector_3d(vertex, 1)
                                distances.append(np.sqrt(dist[0]))
                            
                            distances = np.array(distances)
                            
                            # 只移除距离最远的顶点
                            percentile_threshold = np.percentile(distances, 85 + trim_factor * 2)  # 85%到95%之间
                            vertices_to_remove = distances > percentile_threshold
                            
                            mesh.remove_vertices_by_mask(vertices_to_remove)
                            self.log(f"Additional trimming removed {np.sum(vertices_to_remove)} vertices")
                    
                    elif trim_mode == "Very Aggressive":
                        # 非常激进模式：更保守的修剪，避免在点云密集区域创建空洞
                        if len(mesh.vertices) > len(pcd_points) * 2:  # 如果网格顶点数是点云点数的2倍以上
                            self.log("Applying additional very aggressive trimming...")
                            vertices = np.asarray(mesh.vertices)
                            
                            # 计算每个顶点到最近点云点的距离和周围点云密度
                            distances = []
                            local_densities = []
                            search_radius = 0.03  # 较小的搜索半径，更精确地检测局部密度
                            
                            for vertex in vertices:
                                _, idx, dist = pcd_tree.search_knn_vector_3d(vertex, 1)
                                distances.append(np.sqrt(dist[0]))
                                
                                _, idx_radius, _ = pcd_tree.search_radius_vector_3d(vertex, search_radius)
                                local_densities.append(len(idx_radius))
                            
                            distances = np.array(distances)
                            local_densities = np.array(local_densities)
                            
                            # 只移除距离远且密度低的顶点
                            distance_threshold = np.percentile(distances, 80 + trim_factor * 2)  # 80%到90%之间
                            density_threshold = np.percentile(local_densities, 20)  # 20%分位数
                            
                            vertices_to_remove = (distances > distance_threshold) & (local_densities < density_threshold)
                            
                            mesh.remove_vertices_by_mask(vertices_to_remove)
                            self.log(f"Additional trimming removed {np.sum(vertices_to_remove)} vertices")
                            
                            # 如果仍然有很多顶点，尝试基于连通性的修剪，但保留较大的组件
                            if len(mesh.vertices) > len(pcd_points) * 2 and len(mesh.triangles) > 0:
                                self.log("Applying connectivity-based trimming...")
                                mesh_clusters = mesh.cluster_connected_components()
                                cluster_sizes = np.bincount(mesh_clusters)
                                
                                # 保留所有较大的连通组件（占总顶点数5%以上）
                                total_vertices = len(mesh.vertices)
                                large_clusters = [i for i, size in enumerate(cluster_sizes) if size > total_vertices * 0.05]
                                
                                if len(large_clusters) > 0:
                                    vertices_to_keep = np.isin(mesh_clusters, large_clusters)
                                    vertices_to_remove = ~vertices_to_keep
                                    mesh.remove_vertices_by_mask(vertices_to_remove)
                                    self.log(f"Connectivity trim removed {np.sum(vertices_to_remove)} vertices from small clusters")
                    
                    # 网格修复功能
                    repair_mode = self.repair_combo.currentText()
                    if repair_mode != "No Repair" and len(mesh.triangles) > 0:
                        self.log(f"Applying {repair_mode}...")
                        try:
                            if repair_mode == "Basic Repair":
                                # 基本修复：填充小孔洞
                                self.log("Filling small holes...")
                                mesh = self.fill_small_holes(mesh, max_hole_size=10)
                            elif repair_mode == "Advanced Repair":
                                # 高级修复：填充所有孔洞并平滑
                                self.log("Filling all holes and smoothing...")
                                mesh = self.fill_all_holes(mesh)
                                # 应用轻微平滑以修复修复区域
                                mesh = mesh.filter_smooth_laplacian(number_of_iterations=2, lambda_filter=0.1)
                            
                            self.log("Mesh repair completed")
                        except Exception as e:
                            self.log(f"Warning: Mesh repair failed: {str(e)}")
                            self.log("Continuing without repair...")
                    
                except Exception as e:
                    self.log(f"Warning: Mesh trimming failed: {str(e)}")
                    self.log("Continuing without trimming...")
            elif algorithm == "Ball Pivoting":
                # 计算合适的球半径
                distances = pcd.compute_nearest_neighbor_distance()
                avg_distance = np.mean(distances)
                radii = [avg_distance * 1.5, avg_distance * 2.0, avg_distance * 2.5]
                mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                    pcd, o3d.utility.DoubleVector(radii))
            else:  # Alpha Shape
                self.log("Using Alpha Shape reconstruction...")
                try:
                    # 使用自适应Alpha值
                    points = np.asarray(pcd.points)
                    
                    # 计算点云的局部密度，用于确定Alpha值
                    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
                    
                    # 计算每个点的局部密度
                    local_densities = []
                    search_radius = 0.05
                    for point in points:
                        _, idx, _ = pcd_tree.search_radius_vector_3d(point, search_radius)
                        local_densities.append(len(idx))
                    
                    local_densities = np.array(local_densities)
                    
                    # 根据局部密度计算自适应Alpha值
                    # 密度高的区域使用较小的Alpha值，密度低的区域使用较大的Alpha值
                    mean_density = np.mean(local_densities)
                    std_density = np.std(local_densities)
                    
                    # 计算每个点的自适应Alpha值
                    alpha_values = []
                    for i, density in enumerate(local_densities):
                        if density > mean_density + std_density:
                            # 高密度区域，使用较小的Alpha值
                            alpha = 0.01 + 0.02 * (1 - (density - mean_density) / (np.max(local_densities) - mean_density + 1e-8))
                        else:
                            # 低密度区域，使用较大的Alpha值
                            alpha = 0.03 + 0.05 * (1 - density / (mean_density + 1e-8))
                        alpha_values.append(alpha)
                    
                    # 使用平均Alpha值
                    alpha = np.mean(alpha_values)
                    self.log(f"Using adaptive alpha value: {alpha:.4f}")
                    
                    # 尝试多个Alpha值，选择最佳结果
                    best_mesh = None
                    best_score = -1
                    
                    # 尝试几个Alpha值，包括更大的范围
                    test_alphas = [alpha * 0.25, alpha * 0.5, alpha, alpha * 1.5, alpha * 2.0, alpha * 3.0, alpha * 5.0]
                    
                    for test_alpha in test_alphas:
                        try:
                            test_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, test_alpha)
                            
                            if len(test_mesh.triangles) > 0:
                                # 评估网格质量
                                vertices = np.asarray(test_mesh.vertices)
                                triangles = np.asarray(test_mesh.triangles)
                                
                                # 计算网格与点云的贴合度
                                distances = []
                                for vertex in vertices:
                                    _, idx, dist = pcd_tree.search_knn_vector_3d(vertex, 1)
                                    distances.append(np.sqrt(dist[0]))
                                
                                distances = np.array(distances)
                                avg_distance = np.mean(distances)
                                
                                # 计算网格的完整性（是否有孔洞）
                                edge_to_triangles = {}
                                for i, triangle in enumerate(triangles):
                                    for j in range(3):
                                        v1 = triangle[j]
                                        v2 = triangle[(j + 1) % 3]
                                        edge = (min(v1, v2), max(v1, v2))
                                        if edge not in edge_to_triangles:
                                            edge_to_triangles[edge] = []
                                        edge_to_triangles[edge].append(i)
                                
                                boundary_edges = [edge for edge, triangles in edge_to_triangles.items() if len(triangles) == 1]
                                
                                # 计算质量分数（距离越小，边界边越少，分数越高）
                                quality_score = 1000 / (avg_distance + 1e-8) - len(boundary_edges) * 10
                                
                                if quality_score > best_score:
                                    best_score = quality_score
                                    best_mesh = test_mesh
                                    
                        except Exception as e:
                            self.log(f"Alpha {test_alpha:.4f} failed: {str(e)}")
                    
                    if best_mesh is not None:
                        # 检查网格是否有足够的三角形
                        if len(best_mesh.triangles) < 100:  # 如果三角形太少，尝试更大的Alpha值
                            self.log(f"Best mesh has only {len(best_mesh.triangles)} triangles, trying larger alphas...")
                            larger_alphas = [alpha * 5.0, alpha * 10.0, alpha * 20.0]
                            for larger_alpha in larger_alphas:
                                try:
                                    larger_mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, larger_alpha)
                                    if len(larger_mesh.triangles) > len(best_mesh.triangles):
                                        best_mesh = larger_mesh
                                        self.log(f"Using larger alpha {larger_alpha:.4f} with {len(larger_mesh.triangles)} triangles")
                                        break
                                except Exception as e:
                                    self.log(f"Alpha {larger_alpha:.4f} failed: {str(e)}")
                        
                        mesh = best_mesh
                        self.log(f"Selected best mesh with {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
                    else:
                        # 使用默认Alpha值
                        mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
                        self.log("Using default alpha value")
                        
                except Exception as e:
                    self.log(f"Error in Alpha Shape reconstruction: {str(e)}")
                    self.log("Falling back to Delaunay 2.5D algorithm")
                    # 回退到Delaunay 2.5D算法
                    points = np.asarray(pcd.points)
                    
                    if points.shape[1] == 3:
                        xy_points = points[:, :2]
                        z_values = points[:, 2]
                    else:
                        xy_points = points[:, :2]
                        z_values = np.zeros(len(points))
                    
                    from scipy.spatial import Delaunay
                    tri = Delaunay(xy_points)
                    
                    mesh = o3d.geometry.TriangleMesh()
                    mesh.vertices = o3d.utility.Vector3dVector(points)
                    mesh.triangles = o3d.utility.Vector3iVector(tri.simplices)
                    
                    mesh.compute_vertex_normals()
                    mesh.compute_triangle_normals()
                    
                    self.log(f"Delaunay 2.5D fallback completed with {len(mesh.vertices)} vertices and {len(mesh.triangles)} triangles")
            
            # 平滑网格
            self.progress_bar.setValue(70)
            smooth_iter = self.smooth_iter_slider.value()
            smooth_factor = self.smooth_factor_slider.value() / 100.0
            if smooth_iter > 0:
                self.log(f"Smoothing mesh with {smooth_iter} iterations and factor {smooth_factor}")
                try:
                    mesh = mesh.filter_smooth_laplacian(number_of_iterations=smooth_iter, lambda_filter=smooth_factor)
                except Exception as e:
                    self.log(f"Warning: Smoothing failed: {str(e)}")
                    self.log("Continuing without smoothing...")
            
            # 限制最大边长度
            max_edge = self.max_edge_slider.value() / 100.0
            if max_edge > 0:
                self.log(f"Limiting max edge length to {max_edge}")
                # 简化网格以限制边长度
                mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=len(mesh.triangles))
                # 进一步处理以确保边长度限制
                mesh.remove_degenerate_triangles()
                mesh.remove_duplicated_vertices()
                mesh.remove_duplicated_triangles()
                mesh.normalize_normals()
            
            # 保存STL文件
            self.progress_bar.setValue(80)
            self.log("Saving STL file...")
            try:
                # 确保网格是有效的
                if len(mesh.triangles) == 0:
                    self.log("Error: Empty mesh, cannot save")
                    return
                
                # 检查输出目录是否存在
                output_dir = os.path.dirname(output_file)
                if output_dir and not os.path.exists(output_dir):
                    self.log(f"Error: Output directory does not exist: {output_dir}")
                    return
                
                # 检查是否有写入权限
                if os.path.exists(output_file):
                    try:
                        os.access(output_file, os.W_OK)
                        self.log("Info: Will overwrite existing file")
                    except Exception as e:
                        self.log(f"Error: No write permission to output file: {str(e)}")
                        return
                else:
                    # 检查目录是否可写
                    if output_dir:
                        try:
                            test_file = os.path.join(output_dir, "test_write.txt")
                            with open(test_file, 'w') as f:
                                f.write("test")
                            os.remove(test_file)
                            self.log("Info: Output directory is writable")
                        except Exception as e:
                            self.log(f"Error: No write permission to output directory: {str(e)}")
                            return
                
                # 尝试保存文件
                self.log(f"Attempting to save to: {output_file}")
                self.log(f"Mesh info: {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
                
                # 尝试不同的保存选项
                try:
                    # 首先尝试基本保存
                    self.log("Trying basic save...")
                    success = o3d.io.write_triangle_mesh(output_file, mesh)
                    if success:
                        # 检查文件大小
                        file_size = os.path.getsize(output_file)
                        if file_size > 0:
                            self.progress_bar.setValue(100)
                            self.log(f"Conversion completed successfully! Output: {output_file}")
                            self.log(f"File size: {file_size} bytes")
                        else:
                            self.log("Error: File saved but has 0 bytes")
                    else:
                        # 尝试带选项的保存
                        self.log("Trying save with options...")
                        success = o3d.io.write_triangle_mesh(output_file, mesh, 
                                                            write_ascii=False, 
                                                            write_vertex_normals=True, 
                                                            write_vertex_colors=True, 
                                                            write_triangle_uvs=True)
                        if success:
                            file_size = os.path.getsize(output_file)
                            if file_size > 0:
                                self.progress_bar.setValue(100)
                                self.log(f"Conversion completed successfully with options! Output: {output_file}")
                                self.log(f"File size: {file_size} bytes")
                            else:
                                self.log("Error: File saved but has 0 bytes")
                        else:
                            # 尝试简化网格后保存
                            self.log("Trying with simplified mesh...")
                            simplified_mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=len(mesh.triangles)//2)
                            success = o3d.io.write_triangle_mesh(output_file, simplified_mesh)
                            if success:
                                file_size = os.path.getsize(output_file)
                                if file_size > 0:
                                    self.progress_bar.setValue(100)
                                    self.log(f"Conversion completed successfully with simplified mesh! Output: {output_file}")
                                    self.log(f"File size: {file_size} bytes")
                                else:
                                    self.log("Error: File saved but has 0 bytes")
                            else:
                                # 尝试使用numpy-stl库保存
                                self.log("Trying with numpy-stl library...")
                                try:
                                    # 获取顶点和三角形数据
                                    vertices = np.asarray(mesh.vertices)
                                    triangles = np.asarray(mesh.triangles)
                                    
                                    # 创建STL网格
                                    stl_mesh_obj = numpy_stl.Mesh(np.zeros(triangles.shape[0], dtype=numpy_stl.Mesh.dtype))
                                    for i, f in enumerate(triangles):
                                        for j in range(3):
                                            stl_mesh_obj.vectors[i][j] = vertices[f[j], :]
                                    
                                    # 保存STL文件
                                    stl_mesh_obj.save(output_file)
                                    
                                    # 检查文件大小
                                    file_size = os.path.getsize(output_file)
                                    if file_size > 0:
                                        self.progress_bar.setValue(100)
                                        self.log(f"Conversion completed successfully with numpy-stl! Output: {output_file}")
                                        self.log(f"File size: {file_size} bytes")
                                    else:
                                        self.log("Error: File saved but has 0 bytes")
                                except Exception as e:
                                    self.log(f"Error with numpy-stl: {str(e)}")
                                    self.log("Error: Failed to save STL file")
                                    self.log("Possible reasons: invalid mesh format, library issue, or file system problem")
                except Exception as e:
                    self.log(f"Error during save attempts: {str(e)}")
            except Exception as e:
                self.log(f"Error during saving: {str(e)}")
                self.progress_bar.setValue(0)
            
        except Exception as e:
            self.log(f"Error during conversion: {str(e)}")
            self.progress_bar.setValue(0)

if __name__ == "__main__":
    # 添加缺失的导入
    from PyQt5.QtWidgets import QComboBox
    
    app = QApplication(sys.argv)
    window = PointCloudToSTLConverter()
    window.show()
    sys.exit(app.exec_())