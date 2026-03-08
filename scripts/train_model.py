from ultralytics import YOLO

# 1. 加载预训练模型 (推荐 yolov8n.pt, yolov8s.pt 等)
# n=nano(最快), s=small, m=medium, l=large, x=xlarge(最准)
model = YOLO("models/weights/yolov8n.pt")

# 2. 开始训练
results = model.train(
    data="../data/dataset.yaml",  # 指向你的 yaml 文件
    epochs=100,                # 训练轮数
    imgsz=640,                 # 输入图片尺寸
    batch=16,                  # 批次大小 (根据显存调整，显存小则调小)
    device='cpu',                  # 使用 GPU (0) 或 CPU ('cpu')
    project="runs/detect",     # 保存结果的文件夹
    name="exp1",               # 本次实验的名称
    pretrained=True,           # 是否使用预训练权重 (默认True)
    optimizer="auto",          # 优化器
    verbose=True               # 显示详细日志
)

# 3. 训练完成后，验证模型性能
metrics = model.val()

# 4. 使用新模型进行预测
results = model(r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\data\images\train\1696670622333.jpg")