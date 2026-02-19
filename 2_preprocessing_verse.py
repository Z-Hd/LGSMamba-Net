from light_training.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
import json, os

# 原始数据根目录与子目录（图像与标签需同名配对）
base_dir = "./data/raw_data/Verse2019"
image_dir = "imagesTr"
label_dir = "labelsTr"

if __name__ == "__main__":
    pre = DefaultPreprocessor(
        base_dir=base_dir,
        image_dir=image_dir,
        label_dir=label_dir,
        data_type="CT",
    )
    # 1) 统计
    pre.run_plan()

    # 2) 读取统计文件，提取强度属性并传给 run()
    analysis_path = "./data_analysis_result.txt"
    assert os.path.exists(analysis_path), f"Not found: {analysis_path}"
    with open(analysis_path, "r") as f:
        stats = json.loads(f.read())
    intensity_stats = stats["intensity_statistics_per_channel"]
    # 保证键为字符串，符合 default_preprocessor._normalize 的索引方式
    intensity_stats = {str(k): v for k, v in intensity_stats.items()}

    # 3) 正式处理
    out_spacing = [1.0, 1.0, 1.0]
    output_dir = "./data/fullres/train/"
    all_labels = list(range(1, 26))  # 椎体 1..25（背景0）

    pre.run(
        output_spacing=out_spacing,
        output_dir=output_dir,
        all_labels=all_labels,
        foreground_intensity_properties_per_channel=intensity_stats,
        num_processes=8,
    )