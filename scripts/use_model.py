import os

from ultralytics import YOLO


# 加载模型
def load_model(model_path):
    model = YOLO(model_path)
    return model


# 单张图片预测
def single_predict(model: YOLO, image_path: str,
                   project_path: str = r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\models\runs\detect"):
    """
    单张图片预测
    :param model:
    :param image_path:
    :return:
    """
    results = model.predict(
        source=image_path,
        save=True,
        project=project_path,
        name="single_predict",
        exist_ok=True
    )
    save_dir = os.path.join(project_path, "single_predict")
    return results, save_dir


# 单个视频预测
def single_video_predict(model: YOLO, video_path, save_result=True, show_result=True, stream=True):
    """
    处理视频预测。

    参数:
    - model: 加载好的 YOLO 模型
    - video_path: 视频文件路径
    - save_result: 是否保存带检测框的新视频 (默认保存在 runs/detect/predict/)
    - show_result: 是否实时弹出窗口显示 (需要本地有图形界面)
    """

    # 执行预测
    results = model.predict(
        project=r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\models\runs\detect",
        source=video_path,
        save=save_result,  # 如果为 True，会自动保存结果视频
        show=show_result,  # 如果为 True，会弹出窗口实时显示
        stream=stream  # 【重要】对于长视频，建议开启 stream 模式，节省内存
    )

    # 如果开启了 stream=True，results 是一个生成器 (generator)，需要遍历
    if stream:
        print("开始处理视频帧...")
        for result in results:
            # 在这里可以处理每一帧的结果
            # 例如：result.boxes, result.plot() 等
            pass
        print("视频处理完成。")
    save_path = r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\models\runs\detect\predict"

    return results, save_path


# 图片文件夹批量预测
def batch_predict(
        model,
        image_folder_path,
        save_result=True,
        project_path=r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\models\runs\detect",
        experiment_name="batch_predict",
        show_result=False
):
    """
    对文件夹内的所有图片进行批量预测。

    参数:
    - model: 加载好的 YOLO 模型 (YOLO 实例)
    - image_folder_path: 包含图片的文件夹路径 (支持 jpg, png, bmp 等常见格式)
    - save_result: 是否保存带检测框的图片 (默认 True)
    - project_path: 保存结果的根目录路径 (默认 None，则使用模型默认的 runs/detect)
    - experiment_name: 结果子文件夹名称 (默认 "batch_predict")
    - show_result: 是否实时弹窗显示每张图片 (批量处理时建议设为 False)

    返回:
    - results: 包含所有图片预测结果的列表 (List[Results])
    - save_dir: 检测结果的保存路径。
    - message: 检测结果信息
    """

    # 1. 路径检查
    if not os.path.exists(image_folder_path):
        raise FileNotFoundError(f"错误：找不到图片文件夹 -> {image_folder_path}")

    # 可选：简单检查文件夹内是否有图片，避免空跑
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp')
    files = [f for f in os.listdir(image_folder_path) if f.lower().endswith(valid_extensions)]
    if not files:
        print(f"警告：文件夹 {image_folder_path} 中未找到支持的图片文件。")
        return []

    print(f"开始批量预测，共发现 {len(files)} 张图片...")
    print(f"源路径：{image_folder_path}")

    # 2. 构建预测参数
    predict_kwargs = {
        "source": image_folder_path,
        "save": save_result,
        "show": show_result,
        "stream": False,  # 批量处理图片通常不需要 stream 模式，直接返回列表更方便
        "project": project_path,
        "name": experiment_name,
        "exist_ok": True  # 如果文件夹存在，直接写入，避免自动创建 predict2, predict3...
    }

    # 过滤掉为 None 的参数，防止覆盖模型默认值 (特别是 project)
    predict_kwargs = {k: v for k, v in predict_kwargs.items() if v is not None}

    # 3. 执行预测
    # Ultralytics 会自动遍历文件夹内的所有图片
    results = model.predict(**predict_kwargs)

    # 4. 结果统计与反馈
    if save_result and project_path:
        save_dir = os.path.join(project_path, experiment_name)
        print(f"✅ 预测完成！结果已保存至: {save_dir}")
    elif save_result:
        # 如果没指定 project，结果在默认的 runs/detect/experiment_name
        print(f"✅ 预测完成！结果已保存至默认目录 (runs/detect/{experiment_name})")
    else:
        print("✅ 预测完成！(未保存图片，仅返回内存结果)")

    # 打印简单的统计信息 (例如：多少张图片检测到了物体)
    detected_count = sum(1 for r in results if len(r.boxes) > 0)
    message = f"统计：共处理 {len(results)} 张图片，其中 {detected_count} 张图片检测到目标。"

    return results, save_dir, message


if __name__ == "__main__":
    # 加载模型
    model = load_model(
        r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\runs\detect\runs\detect\exp12\weights\best.pt")

    # 定义检测路径
    img_folder = r"D:\MoonLightningProjects\yolov8_package_classification\express_classification_system\data\images\train"

    # 执行批量预测
    all_results = batch_predict(
        model=model,
        image_folder_path=img_folder,
        save_result=True,
        experiment_name="express_check_01",  # 自定义子文件夹名
        show_result=False  # 批量处理时不弹窗，速度更快
    )
