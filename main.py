from ultralytics import YOLO

# 加载模型
yolo = YOLO("models/weights/yolov8n.pt", task="detect")

# 执行推理
results = yolo(source="1.png")

# 遍历结果（即使只有一张图，results 也是一个列表）
for result in results:
    # 获取检测到的框信息
    boxes = result.boxes

    if len(boxes) == 0:
        print("未检测到任何物体。")
        continue

    # 获取类别索引 (cls) 和 类别名称 (names)
    # result.names 是一个字典 {0: 'person', 1: 'bicycle', ...}
    class_names_dict = result.names

    for box in boxes:
        # 获取类别索引 (tensor 转 int)
        cls_id = int(box.cls[0])

        # 通过索引获取名称
        class_name = class_names_dict[cls_id]

        # 获取置信度
        conf = float(box.conf[0])

        # 获取坐标 (可选)
        # xyxy = box.xyxy[0].tolist()

        print(f"检测到: {class_name}, 置信度: {conf:.2f}")

# 如果你想看所有结果的详细摘要，也可以直接打印 result.summary()
# print(results[0].summary())