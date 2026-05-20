import json
import os
import sys
import time
import webbrowser
from collections import Counter, defaultdict
from datetime import datetime
from typing import List, Dict, Any

import cv2
import numpy as np
import uvicorn
# 主界面
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                               QHBoxLayout, QMenuBar, QMenu,
                               QLabel, QPushButton, QFrame, QTextEdit,
                               QGroupBox, QFileDialog, QMessageBox, QStatusBar,
                               QProgressBar, QSizePolicy, QDialog, QFormLayout, QDoubleSpinBox)
from PySide6.QtGui import QAction, QFont, QIcon, QColor, QPalette, QPixmap, QImage
from PySide6.QtCore import Qt, QTimer, QSize, QThread, Signal
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import FileResponse

from scripts import use_model
from scripts.use_model import single_predict, single_video_predict
from fastapi import FastAPI, Request, Body, Query, Path
from fastapi.templating import Jinja2Templates

from utils.crud import DetectionDB

app = FastAPI()
db = DetectionDB(host='192.168.1.86', user='root', password='mysql_bhjbrr', database='yolov8_records')


# 2. 创建路由，返回模板
@app.get("/ui")
async def read_index():
    return FileResponse("templates/index.html")  # 确保路径指向你的 html 文件


@app.get("/list")
async def add_records(
        page: int = Query(1, description="当前页码", ge=1),  # 增加 ge=1 校验，页码不能小于1
        page_size: int = Query(10, description="每页数量", alias='pageSize', ge=1, le=100),  # 修正description，并增加校验
        class_name: str = Query(None, description="类别名称", alias='className'),
):
    # 1. 获取所有记录
    result = db.get_all_records()

    # 2. 根据类别名称筛选
    if class_name:
        result = result.loc[result['class_name'] == class_name]

    # 3. 计算筛选后的总数
    total = result.shape[0]

    # 4. 进行分页
    # 计算分页的起始和结束索引
    start_idx = (page - 1) * page_size
    end_idx = page * page_size
    result = result.iloc[start_idx:end_idx]

    # 5. 将结果转换为字典列表
    records = result.to_dict(orient='records')

    # 【修正】使用 json.dumps() 返回 JSON 字符串，而不是 json.dump()
    # FastAPI 也可以直接返回 records 字典列表，它会自动处理序列化。
    # 返回一个包含数据和总数的标准响应格式是更好的实践。
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "data": records
    }


@app.delete("/delete/{record_id}")
async def delete_records(
        record_id: int = Path(...),
):
    db.delete_record(record_id)
    return {"message": "删除成功"}


@app.put("/update")
async def update_records(
        record_id: int = Body(..., alias='recordId'),
        new_quantity: int = Body(..., alias='newQuantity'),
):
    db.update_quantity(record_id, new_quantity)
    return {"message": "更新成功"}


# cors跨域中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 允许访问的源，开发允许所有，生产环境需要指定。
    allow_credentials=False,  # 允许携带cookie
    allow_methods=["*"],  # 允许所有请求方法
    allow_headers=["*"],  # 允许所有请求头，token放置的地方。
)

# 1. 配置模板目录
templates = Jinja2Templates(directory="templates")


class CameraThread(QThread):
    """
    后台线程：负责从摄像头捕获视频帧并发出信号。
    """
    # 定义信号：发送处理好的 QImage 给主线程
    frame_ready = Signal(QImage)
    # 定义信号：发送状态信息（如错误、停止）
    status_signal = Signal(str)

    def __init__(self, camera_id=3):
        super().__init__()
        self.camera_id = camera_id
        self.cap = None
        self._running = False
        self._paused = False

    def run(self):
        """线程启动后自动执行的方法"""
        self._running = True

        # 初始化摄像头
        # 0 通常是默认摄像头，如果是笔记本可能也是 0，外置可能是 1
        self.cap = cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            self.status_signal.emit(f"❌ 无法打开摄像头设备 (ID: {self.camera_id})")
            self._running = False
            return

        # 设置分辨率 (可选，提高性能)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.status_signal.emit("✅ 摄像头已启动")

        while self._running:
            if self._paused:
                self.msleep(100)  # 暂停时休眠，减少 CPU 占用
                continue
            time.sleep(3)
            ret, frame = self.cap.read()
            if not ret:
                self.status_signal.emit("⚠️ 读取摄像头帧失败")
                break

            # --- 格式转换 (OpenCV BGR -> Qt RGB) ---
            # OpenCV 默认是 BGR 格式，Qt 需要 RGB
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 获取尺寸
            h, w, ch = rgb_image.shape

            # 创建 QImage 对象
            # bytes_per_line = 3 * w (RGB 每个像素3字节)
            q_image = QImage(rgb_image.data, w, h, 3 * w, QImage.Format_RGB888)

            # 发送信号
            self.frame_ready.emit(q_image)

            # 稍微控制一下帧率，避免占用过高 CPU (可选，通常不需要)
            # self.msleep(1)

        # 清理资源
        self.stop()

    def stop(self):
        """安全停止线程"""
        self._running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        self.wait()  # 等待线程彻底结束

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False


class LogConsole(QTextEdit):
    """
    自定义日志控制台组件。

    继承自 QTextEdit，配置为只读模式，采用深色终端风格配色。
    支持自动滚动到最新日志，并带有时间戳格式化功能。

    Attributes:
        None

    Example:
        console = LogConsole()
        console.append_log("系统启动成功")
    """

    def __init__(self):
        """
        初始化日志控制台。

        设置只读属性、字体样式（Consolas）、背景颜色及滚动条样式。
        """
        super().__init__()
        self.setReadOnly(True)
        self.setFont(QFont("Consolas", 9))
        self.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #00ff00;
                border: 1px solid #444;
                border-radius: 4px;
                padding: 5px;
            }
            QScrollBar:vertical {
                background: #333; width: 10px; border-radius: 5px;
            }
            QScrollBar::handle:vertical {
                background: #555; border-radius: 5px; min-height: 20px;
            }
        """)

    def append_log(self, message):
        """
        向控制台追加一条带时间戳的日志消息，并自动滚动到底部。

        Args:
            message (str): 要显示的日志内容字符串。

        Returns:
            None
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        # 使用 HTML 标签区分时间戳颜色
        html_message = f"<span style='color:#888;'>[{timestamp}]</span> {message}"
        self.append(html_message)
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class StatsPanel(QWidget):
    """
    右侧统计信息面板组件。

    包含三个主要部分：检测总数看板、分类明细列表、性能监控指标（FPS/耗时）。
    采用垂直布局，实时更新数据展示。

    Attributes:
        lbl_total (QLabel): 显示检测总数的标签。
        lbl_cats (QLabel): 显示各类别数量的标签。
        lbl_fps (QLabel): 显示帧率的标签。
        lbl_time (QLabel): 显示推理耗时的标签。
    """

    def __init__(self):
        """
        初始化统计面板及其子控件。

        构建总数、分类、性能三个 GroupBox 并添加到主布局中。
        """
        super().__init__()
        self.init_ui()

    def init_ui(self):
        """
        构建统计面板的用户界面布局。

        创建并配置所有 QLabel 和 QGroupBox，设置样式表以美化显示效果。
        包括大号数字显示、分类列表格式化及性能指标颜色区分。

        Returns:
            None
        """
        layout = QVBoxLayout()
        layout.setSpacing(12)

        # 1. 总数量看板
        total_group = QGroupBox("📦 检测总数")
        total_layout = QVBoxLayout()
        self.lbl_total = QLabel("0")
        self.lbl_total.setAlignment(Qt.AlignCenter)
        self.lbl_total.setFont(QFont("Arial", 28, QFont.Bold))
        self.lbl_total.setStyleSheet("color: #4CAF50; padding: 10px;")

        total_layout.addWidget(self.lbl_total)
        total_group.setLayout(total_layout)

        # 2. 分类明细
        cat_group = QGroupBox("📋 分类明细")
        cat_layout = QVBoxLayout()
        self.lbl_cats = QLabel("box:0\nparcel:0")
        self.lbl_cats.setFont(QFont("Microsoft YaHei", 10))
        self.lbl_cats.setStyleSheet("color: #ddd; line-height: 1.6;")
        cat_layout.addWidget(self.lbl_cats)
        cat_group.setLayout(cat_layout)

        # 3. 性能监控
        perf_group = QGroupBox("⚡ 性能监控")
        perf_layout = QVBoxLayout()
        self.lbl_time = QLabel("耗时:00ms")
        self.lbl_time.setStyleSheet("color: #FF9800; font-size: 12px;")
        perf_layout.addWidget(self.lbl_time)
        perf_group.setLayout(perf_layout)

        layout.addWidget(total_group)
        layout.addWidget(cat_group)
        layout.addWidget(perf_group)
        layout.addStretch()
        self.setLayout(layout)


class MainWindow(QMainWindow):
    """
    快递分类管理系统的主窗口类。

    继承自 QMainWindow，整合了菜单栏、中心工作区（视频显示+控制条）
    和右侧信息面板（统计+日志）。实现了系统的核心交互逻辑框架。

    Attributes:
        display_label (QLabel): 用于显示视频流或图像的中央标签。
        stats_panel (StatsPanel): 右侧统计面板实例。
        log_console (LogConsole): 日志控制台实例。
        btn_start (QPushButton): 开始检测按钮。
        btn_stop (QPushButton): 停止检测按钮。
    """

    def __init__(self):
        """
        初始化主窗口。

        设置窗口标题、大小、基础样式，并依次调用初始化方法
        构建菜单、中心部件和状态栏。记录初始启动日志。
        """
        super().__init__()
        self.setWindowTitle("基于 YOLOv8 的快递分类管理系统 v2.0")
        self.resize(1300, 800)
        self.setStyleSheet("background-color: #2b2b2b; color: #ffffff;")

        self.init_menu_bar()
        self.init_central_widget()
        self.init_status_bar()

        # 默认权重
        self.model = None

        # 摄像头相关变量
        self.camera_thread = None
        self.is_camera_open = False

        self.log("系统启动成功...")
        self.log("等待加载模型权重 (.pt)...")

    def init_menu_bar(self):
        """
        初始化顶部菜单栏。

        创建“文件”、“模型”、“设置”、“帮助”四个主菜单，
        添加相应的 QAction 动作项（如打开图片、加载模型、退出等），
        并绑定对应的槽函数信号。应用自定义 QSS 样式美化菜单。

        Returns:
            None
        """
        menubar = self.menuBar()
        menubar.setStyleSheet("""
            QMenuBar { background-color: #333; color: white; border-bottom: 1px solid #444; }
            QMenuBar::item { padding: 5px 10px; }
            QMenuBar::item:selected { background-color: #555; }
            QMenu { background-color: #333; color: white; border: 1px solid #555; }
            QMenu::item { padding: 5px 20px; }
            QMenu::item:selected { background-color: #4CAF50; color: white; }
        """)

        # --- 文件菜单 ---
        file_menu = menubar.addMenu("文件 (&F)")
        self.act_open_img = QAction("📂 打开图片", self)
        self.act_open_vid = QAction("🎬 打开视频", self)
        self.act_open_cam = QAction("📷 打开摄像头", self)
        self.act_batch = QAction("📑 批量处理", self)
        self.parcel_control = QAction("📦 分类管理", self)
        self.act_exit = QAction("❌ 退出系统", self)

        file_menu.addAction(self.act_open_img)
        file_menu.addAction(self.act_open_vid)
        file_menu.addAction(self.act_open_cam)
        file_menu.addAction(self.act_batch)
        file_menu.addAction(self.parcel_control)
        file_menu.addSeparator()
        file_menu.addAction(self.act_exit)

        # --- 模型菜单 ---
        model_menu = menubar.addMenu("模型 (&M)")
        self.act_load_model = QAction("⬇️ 加载模型权重 (.pt)", self)
        model_menu.addAction(self.act_load_model)

        # --- 帮助菜单 ---
        help_menu = menubar.addMenu("帮助 (&H)")
        self.act_about = QAction("ℹ️ 关于系统", self)
        help_menu.addAction(self.act_about)

        # 绑定信号与槽
        self.act_load_model.triggered.connect(self.load_model)
        self.act_open_cam.triggered.connect(self.open_camera)
        self.act_open_img.triggered.connect(self.open_image)
        self.act_batch.triggered.connect(self.open_folder_batch)
        self.act_open_vid.triggered.connect(self.open_video)
        self.parcel_control.triggered.connect(self.open_browser)
        self.act_exit.triggered.connect(self.close)
        self.act_about.triggered.connect(self.show_about)

    # 打开网页
    def open_browser(self):

        # 使用 webbrowser 模块打开 URL
        # webbrowser.open() 默认行为就是尝试在浏览器的新标签页中打开链接
        webbrowser.open(
            r'http://localhost:8081/ui')

    def init_central_widget(self):
        """
        初始化中心工作区和右侧信息面板。

        构建主布局（QHBoxLayout），左侧为视频显示区 + 底部控制条（占 70%），
        右侧为统计面板 + 日志窗口（占 30%）。
        设置所有子控件的样式、大小策略和初始文本。

        Returns:
            None
        """
        central_widget = QWidget()
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # === 左侧/中部工作区 (70%) ===
        work_area = QWidget()
        work_layout = QVBoxLayout(work_area)
        work_layout.setContentsMargins(15, 15, 15, 15)
        work_layout.setSpacing(15)

        # 1. 视频/图像显示区域
        self.display_label = QLabel("欢迎使用快递分类系统\n请点击上方菜单 [模型] -> [加载模型权重] 开始")
        self.display_label.setAlignment(Qt.AlignCenter)
        self.display_label.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                border: 2px dashed #555;
                border-radius: 8px;
                color: #888;
                font-size: 16px;
            }
        """)
        self.display_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.display_label.setMinimumHeight(450)
        work_layout.addWidget(self.display_label, stretch=1)

        # 2. 底部控制条
        control_frame = QFrame()
        control_frame.setStyleSheet("background-color: #333; border-radius: 8px; padding: 5px;")
        control_layout = QHBoxLayout(control_frame)
        control_layout.setContentsMargins(10, 8, 10, 8)

        btn_common_style = """
            QPushButton {
                background-color: #444; color: white; border: none; 
                padding: 8px 16px; border-radius: 4px; font-weight: bold; font-size: 13px;
            }
            QPushButton:hover { background-color: #555; }
            QPushButton:pressed { background-color: #333; }
        """

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setStyleSheet("""
            QProgressBar { background-color: #555; border-radius: 3px; }
            QProgressBar::chunk { background-color: #4CAF50; border-radius: 3px; }
        """)
        control_layout.addWidget(self.progress_bar, stretch=1)

        work_layout.addWidget(control_frame)
        main_layout.addWidget(work_area, stretch=3)

        # === 右侧信息面板 (30%) ===
        right_panel = QFrame()
        right_panel.setStyleSheet("background-color: #2b2b2b; border-left: 1px solid #444;")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(15, 15, 15, 15)
        right_layout.setSpacing(15)

        self.stats_panel = StatsPanel()
        right_layout.addWidget(self.stats_panel)

        log_group = QGroupBox("📝 系统运行日志")
        log_group.setStyleSheet("QGroupBox { font-weight: bold; color: #aaa; }")
        log_layout = QVBoxLayout()
        self.log_console = LogConsole()
        log_layout.addWidget(self.log_console)
        log_group.setLayout(log_layout)
        right_layout.addWidget(log_group, stretch=1)

        main_layout.addWidget(right_panel, stretch=1)
        self.setCentralWidget(central_widget)

    def init_status_bar(self):
        """
        初始化底部状态栏。

        创建 QStatusBar 对象，设置默认样式和初始提示消息。
        用于显示简短的系统状态、当前操作提示或错误信息。

        Returns:
            None
        """
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.setStyleSheet("QStatusBar { background-color: #333; color: #aaa; }")
        self.status_bar.showMessage("就绪 | 模型状态：未加载 | 设备：CPU")

    def log(self, message):
        """
        统一的日志记录接口。

        将消息同时输出到右侧的日志控制台（带时间戳）和底部状态栏（短暂显示）。

        Args:
            message (str): 需要记录的日志内容。

        Returns:
            None
        """
        self.log_console.append_log(message)
        self.status_bar.showMessage(message, 4000)

    def load_model(self):
        """
        处理“加载模型”菜单动作。

        弹出文件选择对话框让用户选择 .pt 权重文件。
        选择后模拟加载过程（更新进度条和日志），实际项目中需在此处调用 YOLO 模型加载逻辑。

        Returns:
            None
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "选择模型权重文件", "", "PyTorch Models (*.pt)")
        if file_path:
            self.log(f"正在加载模型：{file_path} ...")
            self.model = use_model.load_model(file_path)
            self.progress_bar.setValue(50)
            # 模拟异步加载延迟
            QTimer.singleShot(800, lambda: self.finish_loading(file_path))

    def finish_loading(self, path):
        """
        完成模型加载后的回调处理。

        更新进度条至 100%，修改界面状态提示模型已就绪，
        并更改显示区域的样式以表示激活状态。

        Args:
            path (str): 已加载的模型文件路径。

        Returns:
            None
        """
        self.progress_bar.setValue(100)
        self.log("✅ 模型加载成功！系统已就绪。")
        self.status_bar.showMessage(f"模型已加载：{path.split('/')[-1]}")
        self.display_label.setText("模型已就绪\n请点击 [开始检测] 或打开摄像头")
        self.display_label.setStyleSheet(
            "QLabel { background-color: #1a1a1a; border: 2px solid #4CAF50; color: #4CAF50; font-size: 18px; font-weight: bold; }")

    def open_camera(self):
        """打开摄像头并开启实时检测"""
        if self.is_camera_open:
            self.log("⚠️ 摄像头已经在运行中")
            return

        self.log("📷 正在初始化摄像头并启动实时检测...")
        self.display_label.setText("⏳ 正在连接摄像头...\n请稍候")
        self.display_label.setStyleSheet(
            "QLabel { background-color: #222; color: #fff; border: 1px solid #555; font-size: 14px; }"
        )

        # 1. 创建线程 (ID 请根据实际情况修改，通常 0 是内置，1 是外接)
        self.camera_thread = CameraThread(camera_id=1)

        # 2. 连接信号
        # 关键变化：收到帧后，直接送入 handle_frame_and_detect 处理
        self.camera_thread.frame_ready.connect(self.handle_frame_and_detect)
        self.camera_thread.status_signal.connect(self.log)

        # 3. 启动
        self.camera_thread.start()
        self.is_camera_open = True

        self.log("✅ 实时检测已启动 (3秒检测一次)")

    def open_folder_batch(self):
        """
        [PySide6] 处理“打开文件夹批量检测”菜单动作。
        流程：
        1. 弹出对话框选择文件夹。
        2. 获取文件夹内所有图片路径。
        3. 循环执行模型检测。
        4. 更新日志和统计信息。
        5. 处理结束后，显示最后一张图片的结果。
        """
        # 1. 弹出文件夹选择对话框
        folder_path = QFileDialog.getExistingDirectory(
            self,
            "选择包含图片的文件夹",
            "D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\data\images\val"
        )

        if not folder_path:
            return

        self.log(f"📂 正在扫描文件夹：{folder_path} ...")

        # 定义支持的图片后缀
        valid_extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp')

        # 2. 获取所有图片文件
        import glob
        import os

        image_files = []

        for ext in valid_extensions:
            # 使用 glob 获取匹配的文件，os.path.join 确保路径正确
            image_files.extend(glob.glob(os.path.join(folder_path, ext)))
            # 同时也检查大写后缀 (可选，Windows通常不区分，但Linux区分)
            image_files.extend(glob.glob(os.path.join(folder_path, ext.upper())))

        # 去重并排序 (可选)
        image_files = sorted(list(set(image_files)))

        if not image_files:
            QMessageBox.information(self, "提示", "该文件夹内没有找到支持的图片文件。")
            return

        self.log(f"🔍 发现 {len(image_files)} 张图片，开始批量检测...")
        self.status_bar.showMessage(f"正在处理文件夹：共 {len(image_files)} 张图片")

        # 禁用按钮防止重复点击 (假设你有 self.btn_open 或类似的控件)
        # self.setEnabled(False)

        total_count_all = 0
        last_result_path = None
        save_dir = None
        class_count_dict = defaultdict(int)
        total_consume_time = 0
        try:
            # 3. 循环处理每一张图片
            for i, file_path in enumerate(image_files):
                filename = os.path.basename(file_path)
                self.log(f"[{i + 1}/{len(image_files)}] 正在处理：{filename} ...")

                # 更新状态栏
                self.status_bar.showMessage(f"处理中：{filename} ({i + 1}/{len(image_files)})")

                # 【关键】强制刷新界面，让日志和状态栏动起来
                QApplication.processEvents()

                try:
                    # 执行检测
                    # 注意：这里假设 single_predict 返回的 save_dir 是一致的
                    results, save_dir = single_predict(self.model, file_path)
                    data = self.extract_detection_details(results)

                    # 累积统计
                    total_count_all += data['total_count']
                    for key, value in data['class_counts'].items():
                        class_count_dict[key] = class_count_dict.get(key, 0) + value
                    total_consume_time += data['time_ms']

                    # 构建结果图片路径 (逻辑同单图处理)
                    result_filename = os.path.basename(file_path)
                    result_image_path = os.path.join(save_dir, result_filename)
                    if data['class_counts'].get('box'):
                        db.add_record('box(纸箱)', file_type='图片', file_path=result_image_path,
                                      quantity=data['class_counts']['box'], detection_time=datetime.now())
                    if data['class_counts'].get('parcel'):
                        db.add_record('parcel(异形包裹)', file_type='图片', file_path=result_image_path,
                                      quantity=data['class_counts']['parcel'], detection_time=datetime.now())

                    # 记录最后一个成功的路径，用于最后显示
                    if os.path.exists(result_image_path):
                        last_result_path = result_image_path


                except Exception as e:
                    self.log(f"❌ 图片处理失败 ({filename}): {str(e)}")
                    continue

            # --- 循环结束后的收尾工作 ---
            self.stats_panel.lbl_cats.setText(f"{dict(class_count_dict)}")
            self.log(f"✅ 批量检测全部完成！共处理 {len(image_files)} 张。")
            self.log(f"📁 结果保存目录：{save_dir}")

            # 更新看板 (这里显示的是最后一张图的详细数据，或者你可以修改为显示平均值/总和)
            # 如果想显示总数，可以手动构造一个数据字典
            self.stats_panel.lbl_total.setText(f"{total_count_all} (总计)")
            self.stats_panel.lbl_time.setText(f"耗时:{np.round(total_consume_time, 2)}ms")
            self.status_bar.showMessage("批量处理完成")

            # 4. 显示最后一张结果图 (可选：也可以选择显示第一张，或者不显示)
            if last_result_path:
                result_pixmap = QPixmap(last_result_path)
                if not result_pixmap.isNull():
                    self._display_pixmap(result_pixmap)
                    self.log(f"🖼️ 预览显示最后一张结果：{os.path.basename(last_result_path)}")
                else:
                    self.log("⚠️ 处理完成，但无法加载结果预览图。")
            else:
                self.log("⚠️ 处理完成，但未生成任何结果图片。")

        except Exception as e:
            self.log(f"❌ 批量处理发生严重错误：{str(e)}")
            QMessageBox.critical(self, "错误", f"批量处理中断:\n{str(e)}")

        finally:
            # 恢复界面状态
            # self.setEnabled(True)
            pass

    def open_image(self):
        """
        [PySide6] 处理“打开图片”菜单动作。
        流程：
        1. 弹出对话框选择图片。
        2. 显示原始图片 (让用户确认)。
        3. 执行模型检测 (single_predict)。
        4. 自动加载并显示带有检测框的结果图片。
        """
        # 1. 弹出文件选择对话框
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择检测图片",
            "",
            "Image Files (*.jpg *.jpeg *.png *.bmp *.webp)"
        )

        if not file_path:
            return

        self.log(f"正在加载图片：{file_path} ...")

        try:
            # --- 第一步：加载并显示原始图片 ---
            original_pixmap = QPixmap(file_path)
            if original_pixmap.isNull():
                raise ValueError("无法读取图片文件，格式可能不支持或文件已损坏。")

            # 显示原图
            self._display_pixmap(original_pixmap)
            self.log("✅ 图片加载成功，开始执行检测...")
            self.status_bar.showMessage(f"当前图片：{os.path.basename(file_path)} | 状态：检测中")

            # 【关键】强制刷新界面事件队列
            # 确保在运行耗时的 model.predict 之前，UI 先显示出原图和"检测中"的状态
            QApplication.processEvents()

            # --- 第二步：执行检测 ---
            # 调用你的 single_predict 函数
            results, save_dir = single_predict(self.model, file_path)
            data = self.extract_detection_details(results)
            # 更新看板
            self.stats_panel.lbl_total.setText(f"{data['total_count']}")
            self.stats_panel.lbl_time.setText(f"耗时:{data['time_ms']}ms")
            self.stats_panel.lbl_cats.setText(f"{data['class_counts']}")

            # --- 第三步：构建结果图片路径并显示 ---
            # 逻辑分析：
            # 你的 single_predict 中设置了 save=True, project=..., experiment_name="single_predict"
            # YOLOv8 默认会将结果图片保存在：project/experiment_name/ 目录下
            # 且文件名通常与输入文件名保持一致 (例如 input.jpg -> output/input.jpg)

            result_filename = os.path.basename(file_path)
            result_image_path = os.path.join(save_dir, result_filename)

            # 尝试加载结果图
            if os.path.exists(result_image_path):
                result_pixmap = QPixmap(result_image_path)
                if not result_pixmap.isNull():
                    # 成功加载，显示检测结果图
                    self._display_pixmap(result_pixmap)
                    self.log(f"✅ 检测完成！结果已显示。")
                    self.log(f"📁 结果保存至：{result_image_path}")
                    self.status_bar.showMessage(f"检测完成 | 结果：{result_filename}")
                else:
                    self.log(f"⚠️ 结果文件存在但无法加载 (可能文件损坏): {result_image_path}")
                    self.status_bar.showMessage("检测完成 (图片加载失败)")
            else:
                # 如果默认路径找不到，启动备选方案
                self.log(f"⚠️ 未在预期路径找到结果图：{result_image_path}")
                self.log("🔍 正在尝试查找目录下最新的图片...")

                if os.path.isdir(save_dir):
                    # 获取目录下所有图片文件
                    files = [
                        os.path.join(save_dir, f)
                        for f in os.listdir(save_dir)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
                    ]

                    if files:
                        # 按修改时间排序，取最新的
                        files.sort(key=os.path.getmtime, reverse=True)
                        latest_file = files[0]

                        # 确保不是原图本身 (虽然原图通常不在 save_dir，但以防万一)
                        if os.path.abspath(latest_file) != os.path.abspath(file_path):
                            alt_pixmap = QPixmap(latest_file)
                            if not alt_pixmap.isNull():
                                self._display_pixmap(alt_pixmap)
                                self.log(f"✅ 已加载最新生成的结果图：{os.path.basename(latest_file)}")
                                self.status_bar.showMessage(f"检测完成 (已加载：{os.path.basename(latest_file)})")
                            else:
                                self.status_bar.showMessage("检测完成 (未找到有效结果图)")
                        else:
                            self.status_bar.showMessage("检测完成 (未生成新图片)")
                    else:
                        self.status_bar.showMessage("检测完成 (目录为空)")
                else:
                    self.status_bar.showMessage("检测完成 (保存目录不存在)")
            if data['class_counts'].get('box'):
                db.add_record('box(纸箱)', file_type='图片', file_path=result_image_path,
                              quantity=data['class_counts']['box'], detection_time=datetime.now())
            if data['class_counts'].get('parcel'):
                db.add_record('parcel(异形包裹)', file_type='图片', file_path=result_image_path,
                              quantity=data['class_counts']['parcel'], detection_time=datetime.now())



        except Exception as e:
            self.log(f"❌ 处理失败：{str(e)}")
            QMessageBox.critical(self, "错误", f"无法完成检测:\n{str(e)}")
            # 出错时尝试恢复显示原图
            if 'original_pixmap' in locals():
                self._display_pixmap(original_pixmap)

    def open_video(self):
        """
        处理“打开视频”菜单动作。

        弹出文件选择对话框让用户选择视频文件（支持 mp4, avi, mkv 等）。
        选择后，更新界面状态提示视频已加载。
        注意：实际的视频帧读取和播放需要结合 QThread + OpenCV 实现，此处为框架接入点。

        Returns:
            None
        """
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择检测视频",
            "",
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv)"
        )

        if file_path:
            self.log(f"正在加载视频文件：{file_path} ...")

            # 更新显示区域提示
            self.display_label.setText(
                f"🎬 视频已加载\n文件：{file_path.split('/')[-1]}\n\n自动执行检测")
            self.display_label.setStyleSheet("""
                   QLabel {
                       background-color: #1a1a1a;
                       border: 2px solid #2196F3;
                       border-radius: 8px;
                       color: #2196F3;
                       font-size: 16px;
                       padding: 20px;
                   }
               """)

            self.log("✅ 视频加载成功。等待开始指令...")
            self.status_bar.showMessage(f"当前视频：{file_path.split('/')[-1]}")

            # 存储视频路径供后续线程使用
            self.current_video_path = file_path
            results_iter = single_video_predict(self.model, video_path=self.current_video_path)
            for result in results_iter:
                data = self.extract_detection_details(result)
                self.stats_panel.lbl_total.setText(f"{data['total_count']}")
                self.stats_panel.lbl_time.setText(f"耗时:{data['time_ms']}ms")
                self.stats_panel.lbl_cats.setText(f"{data['class_counts']}")
                if data['class_counts'].get('box'):
                    db.add_record('box(纸箱)', file_type='图片', file_path=file_path,
                                  quantity=data['class_counts']['box'], detection_time=datetime.now())
                if data['class_counts'].get('parcel'):
                    db.add_record('parcel(异形包裹)', file_type='图片', file_path=file_path,
                                  quantity=data['class_counts']['parcel'], detection_time=datetime.now())
            self.log(
                r"检测完毕！存储路径为：D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\models\runs\detect")

    def show_about(self):
        """
        显示“关于系统”对话框。

        弹出 QMessageBox，展示软件版本、技术栈、开发者信息等元数据。

        Returns:
            None
        """
        QMessageBox.about(self, "关于系统",
                          "<h3>快递分类管理系统 v2.0</h3>"
                          "<p>基于 PySide6 和 YOLOv8 开发</p>")

    def closeEvent(self, event):
        """
        重写窗口关闭事件处理函数。

        在用户尝试关闭窗口时弹出确认对话框，防止误操作。
        若用户确认退出，则记录日志并接受事件；否则忽略事件。

        Args:
            event (QCloseEvent): 关闭事件对象。

        Returns:
            None
        """
        reply = QMessageBox.question(self, '确认退出', '确定要退出系统吗？',
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.log("系统正在安全关闭...")
            if self.is_camera_open:
                self.log("检测到窗口关闭，正在清理摄像头资源...")
                self.close_camera()
            event.accept()
        else:
            event.ignore()

    def _display_pixmap(self, pixmap):
        """
        [PySide6] 辅助函数：统一处理图片的缩放、居中及样式设置
        """
        if pixmap.isNull():
            return

        label_size = self.display_label.size()

        # 留出边距 (20px)，防止图片贴边
        target_size = label_size - QSize(20, 20)

        if target_size.width() > 0 and target_size.height() > 0:
            scaled_pixmap = pixmap.scaled(
                target_size,
                Qt.AspectRatioMode.KeepAspectRatio,  # PySide6 枚举写法
                Qt.TransformationMode.SmoothTransformation  # PySide6 枚举写法
            )
        else:
            scaled_pixmap = pixmap

        self.display_label.setPixmap(scaled_pixmap)
        self.display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)  # PySide6 枚举写法

        # 设置统一的深色背景样式
        self.display_label.setStyleSheet("""
            QLabel {
                background-color: #1a1a1a;
                border: 1px solid #444;
                border-radius: 8px;
                color: #fff;
            }
        """)

    # 提取results列表中的具体信息
    def extract_detection_details(self, results: List) -> Dict[str, Any]:
        """
        从 YOLOv8 的 results 列表中提取详细检测信息。

        参数:
            results: model.predict() 返回的列表 (List[Results])

        返回:
            dict: 包含以下键的字典
                - 'success': bool (是否成功提取)
                - 'total_count': int (总目标数)
                - 'class_counts': dict (各类别数量统计 {'person': 2, 'car': 1})
                - 'targets': list (每个目标的详细信息列表)
                - 'time_ms': float (总耗时，毫秒)
                - 'error': str (如果失败，包含错误信息)
        """
        # 初始化返回结构
        result_data = {
            'success': False,
            'total_count': 0,
            'class_counts': {},
            'targets': [],
            'time_ms': 0.0,
            'error': None
        }

        try:
            # 1. 基础校验
            if not results or len(results) == 0:
                result_data['error'] = "Results 列表为空"
                return result_data
            # 如果是批量预测，可以遍历 results 列表
            res = results[0]

            # 2. 检查是否有检测结果 (boxes)
            if res.boxes is None or len(res.boxes) == 0:
                # 没有检测到目标，但这不算错误，只是数量为0
                result_data['success'] = True
                return result_data

            # 3. 获取耗时 (speed 字典)
            # speed 格式: {'preprocess': x, 'inference': y, 'postprocess': z} (单位 ms)
            if hasattr(res, 'speed') and res.speed:
                result_data['time_ms'] = sum(res.speed.values())
            else:
                result_data['time_ms'] = 0.0

            # 4. 提取核心数据 (Tensor -> CPU -> Numpy)
            # 确保在 CPU 上处理，避免 GPU 张量直接操作报错
            boxes = res.boxes
            cls_ids = boxes.cls.cpu().numpy().astype(int)  # 类别 ID
            confidences = boxes.conf.cpu().numpy()  # 置信度
            xyxy = boxes.xyxy.cpu().numpy()  # 坐标 [x1, y1, x2, y2]

            # 获取类别名称映射字典 {id: name}
            names_map = res.names if hasattr(res, 'names') else {}

            # 5. 统计各类别数量
            # 使用 Counter 统计 ID 频次，然后转换为名称
            id_counts = Counter(cls_ids)
            class_counts = {}
            for cid, count in id_counts.items():
                name = names_map.get(cid, f"Unknown_{cid}")
                class_counts[name] = count

            result_data['class_counts'] = class_counts
            result_data['total_count'] = len(cls_ids)

            # 6. 构建每个目标的详细列表
            targets = []
            for i in range(len(cls_ids)):
                cid = cls_ids[i]
                conf = float(confidences[i])
                x1, y1, x2, y2 = map(float, xyxy[i])
                name = names_map.get(cid, f"Unknown_{cid}")

                target_info = {
                    'index': i,
                    'class_id': cid,
                    'class_name': name,
                    'confidence': conf,
                    'confidence_percent': f"{conf * 100:.1f}%",
                    'bbox': {
                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                        'width': x2 - x1,
                        'height': y2 - y1
                    },
                    'center': ((x1 + x2) / 2, (y1 + y2) / 2)
                }
                targets.append(target_info)

            result_data['targets'] = targets
            result_data['success'] = True

        except Exception as e:
            result_data['error'] = str(e)
            # 可以在这里打印日志 self.log(f"提取数据出错: {e}")

        return result_data

    # 摄像头方法
    def close_camera(self):
        if not self.is_camera_open:
            return
        self.log("🛑 停止实时检测与摄像头...")
        if self.camera_thread:
            self.camera_thread.stop()
            try:
                self.camera_thread.frame_ready.disconnect(self.handle_frame_and_detect)
                self.camera_thread.status_signal.disconnect(self.log)
            except:
                pass
            self.camera_thread = None

        self.display_label.clear()
        self.display_label.setText("📷 已关闭")
        self.is_camera_open = False
        # 清空统计
        self.lbl_total.setText("0")
        self.lbl_stats.setText("-")

    # 单帧检测
    def handle_frame_and_detect(self, q_image: QImage):
        """
        核心流程：接收帧 -> YOLO 推理 -> 绘制边框 -> 更新 UI
        """
        # --- 步骤 1: 格式转换 (QImage -> OpenCV BGR) ---
        # 为了传给 YOLO，我们需要 numpy 数组
        width = q_image.width()
        height = q_image.height()
        ptr = q_image.bits()

        # 转换为 numpy (RGB)
        img_rgb = np.array(ptr).reshape(height, width, 3)
        # 转为 BGR (OpenCV/YOLO 标准)
        frame_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # --- 步骤 2: 执行 YOLO 推理 ---
        try:
            # 假设 self.model 已经加载 (yolo = YOLO('model.pt'))
            # verbose=False 避免控制台刷屏
            results = self.model.predict(source=frame_bgr, verbose=False, conf=0.6)

            # 提取数据 (调用你之前封装好的方法)
            # 注意：你的 extract_detection_details 可能需要微调以接受单张图的 results
            data = self.extract_detection_details(results)

            # 更新统计 UI (总数、类别等)
            if data['success']:
                self.stats_panel.lbl_total.setText(str(data['total_count']))
                self.stats_panel.lbl_time.setText(f"{data['time_ms']:.1f} ms")

                stats_str = ", ".join([f"{k}: {v}" for k, v in data['class_counts'].items()])
                self.log(stats_str if stats_str else "无目标")

                if data['class_counts'].get('box'):
                    db.add_record('box(纸箱)', file_type='图片',
                                  quantity=data['class_counts']['box'], detection_time=datetime.now())
                if data['class_counts'].get('parcel'):
                    db.add_record('parcel(异形包裹)', file_type='图片',
                                  quantity=data['class_counts']['parcel'], detection_time=datetime.now())
            else:
                self.log("解析错误")

        except Exception as e:
            self.log(f"❌ 检测异常：{e}")
            data = {'targets': []}  # 出错时设为空

        # --- 步骤 3: 在图像上绘制边框 (Drawing) ---
        # 我们在 numpy (BGR) 上画图，然后再转回 Qt 显示
        display_frame = frame_bgr.copy()

        if data.get('targets'):
            for target in data['targets']:
                bbox = target['bbox']
                x1, y1, x2, y2 = int(bbox['x1']), int(bbox['y1']), int(bbox['x2']), int(bbox['y2'])
                name = target['class_name']
                conf = target['confidence_percent']

                # 随机颜色或固定颜色 (这里用绿色)
                color = (0, 255, 0)
                thickness = 2

                # 画矩形
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, thickness)

                # 画标签背景
                label_text = f"{name} {conf}"
                (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
                cv2.rectangle(display_frame, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)

                # 画文字 (白色)
                cv2.putText(display_frame, label_text, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        # --- 步骤 4: 转换回 QImage 并显示 ---
        # BGR -> RGB
        display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        h, w, ch = display_rgb.shape
        q_result_image = QImage(display_rgb.data, w, h, 3 * w, QImage.Format_RGB888)

        # 更新 Label
        pixmap = QPixmap.fromImage(q_result_image)
        # 自适应缩放
        scaled_pixmap = pixmap.scaled(self.display_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.display_label.setPixmap(scaled_pixmap)


if __name__ == "__main__":
    # 启用高 DPI 缩放支持，防止高分屏模糊
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    app = QApplication(sys.argv)

    # 全局字体设置
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)

    # 设置应用样式为 Fusion，确保跨平台一致性
    app.setStyle("Fusion")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())
