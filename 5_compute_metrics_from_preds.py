# compute_metrics_from_preds.py
# 用法示例：
#   python compute_metrics_from_preds.py \
#       --pred_dir /root/autodl-tmp/SegMamba/prediction_results/verse \
#       --gt_dir   /root/autodl-tmp/SegMamba/data/raw_data/Verse2019/labelsTr \
#       --out_dir  /root/autodl-tmp/SegMamba/prediction_results/result_metrics

import os
import argparse
import numpy as np
import pandas as pd
import SimpleITK as sitk
from medpy import metric
import torch
from tqdm import tqdm

NUM_CLASSES = 26  # VERSE: 0 背景，1..25 前景

def stem_from_path(p: str) -> str:
    b = os.path.basename(p)
    if b.endswith(".nii.gz"):
        return b[:-7]
    if b.endswith(".nii"):
        return b[:-4]
    return os.path.splitext(b)[0]

def convert_labels(labels, num_classes=NUM_CLASSES, ignore_background=True):
    # labels: np.ndarray (Z,Y,X) 或 torch.Tensor
    if isinstance(labels, np.ndarray):
        labels_t = torch.from_numpy(labels)
    else:
        labels_t = labels
    labels_t = labels_t.long()
    start_cls = 1 if ignore_background else 0
    C = (num_classes - 1) if ignore_background else num_classes
    chans = []
    for cls in range(start_cls, start_cls + C):
        chans.append(labels_t == cls)
    one_hot = torch.stack(chans, dim=0).float()  # (C,Z,Y,X)
    return one_hot

def cal_metric(gt_bin: np.ndarray, pred_bin: np.ndarray, voxel_spacing):
    # 输入为二值 (Z,Y,X)
    if pred_bin.sum() > 0 and gt_bin.sum() > 0:
        dice = metric.binary.dc(pred_bin, gt_bin)
        hd95 = metric.binary.hd95(pred_bin, gt_bin, voxelspacing=voxel_spacing)
        return float(dice), float(hd95)
    else:
        # 若一方全空，给出 0 与较大 HD95
        return 0.0, 50.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, default="/root/autodl-tmp/SegMamba/prediction_results/verse")
    parser.add_argument("--gt_dir",   type=str, default="/root/autodl-tmp/SegMamba/data/raw_data/Verse2019/labelsTs")
    parser.add_argument("--out_dir",  type=str, default="/root/autodl-tmp/SegMamba/prediction_results/result_metrics")
    args = parser.parse_args()

    pred_dir = args.pred_dir
    gt_dir = args.gt_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    # 收集预测文件
    preds = [os.path.join(pred_dir, f) for f in os.listdir(pred_dir) if f.endswith((".nii", ".nii.gz"))]
    preds.sort()
    if not preds:
        print(f"ERROR: no predictions found in {pred_dir}")
        return

    case_names, per_case_per_class_dice, per_case_per_class_hd95 = [], [], []
    skipped = 0

    for p in tqdm(preds, desc="Evaluating"):
        name = stem_from_path(p)
        # GT 允许 .nii.gz 或 .nii
        gt_path = os.path.join(gt_dir, f"{name}.nii.gz")
        if not os.path.exists(gt_path):
            alt = os.path.join(gt_dir, f"{name}.nii")
            if os.path.exists(alt):
                gt_path = alt
        if not os.path.exists(gt_path):
            print(f"WARNING: GT not found, skip: {gt_path}")
            skipped += 1
            continue

        try:
            gt_itk = sitk.ReadImage(gt_path)
            pred_itk = sitk.ReadImage(p)
        except Exception as e:
            print(f"WARNING: read error for {name}, skip. {e}")
            skipped += 1
            continue

        # spacing：sitk 为 (x,y,z)，需转 (z,y,x)
        sx, sy, sz = gt_itk.GetSpacing()
        voxel_spacing = (sz, sy, sx)

        gt_arr = sitk.GetArrayFromImage(gt_itk).astype(np.int32)    # (Z,Y,X)
        pred_arr = sitk.GetArrayFromImage(pred_itk).astype(np.int32)

        # one-hot（忽略背景）
        gt_oh = convert_labels(gt_arr).numpy()      # (C,Z,Y,X)
        pred_oh = convert_labels(pred_arr).numpy()  # (C,Z,Y,X)
        C = gt_oh.shape[0]

        dice_list, hd95_list = [], []
        for c in range(C):
            d, h = cal_metric(gt_oh[c] > 0, pred_oh[c] > 0, voxel_spacing)
            dice_list.append(d)
            hd95_list.append(h)

        case_names.append(name)
        per_case_per_class_dice.append(dice_list)
        per_case_per_class_hd95.append(hd95_list)

    if not case_names:
        print("ERROR: no valid cases to evaluate.")
        return

    dice_arr = np.asarray(per_case_per_class_dice)   # (N, C)
    hd95_arr = np.asarray(per_case_per_class_hd95)   # (N, C)

    # 保存原始矩阵（便于后续分析）
    np.save(os.path.join(out_dir, "verse_metrics_dice_test.npy"), dice_arr)
    np.save(os.path.join(out_dir, "verse_metrics_hd95_test.npy"), hd95_arr)
    with open(os.path.join(out_dir, "verse_cases_test.txt"), "w") as f:
        f.write("\n".join(case_names))

    # 表 1：每病例-每类 Dice
    dice_cols = {f"class_{i+1}": dice_arr[:, i] for i in range(dice_arr.shape[1])}
    df_dice = pd.DataFrame({"case": case_names, **dice_cols})
    df_dice.to_csv(os.path.join(out_dir, "verse_per_case_per_class_dice_test.csv"), index=False)

    # 表 2：每病例-每类 HD95
    hd95_cols = {f"class_{i+1}": hd95_arr[:, i] for i in range(hd95_arr.shape[1])}
    df_hd95 = pd.DataFrame({"case": case_names, **hd95_cols})
    df_hd95.to_csv(os.path.join(out_dir, "verse_per_case_per_class_hd95_test.csv"), index=False)

    # 表 3：每病例汇总（全类平均）
    df_case = pd.DataFrame({
        "case": case_names,
        "dice_mean": dice_arr.mean(axis=1),
        "dice_std": dice_arr.std(axis=1),
        "hd95_mean": hd95_arr.mean(axis=1),
        "hd95_std": hd95_arr.std(axis=1),
    })
    df_case.to_csv(os.path.join(out_dir, "verse_per_case_summary_test.csv"), index=False)

    # 表 4：每类汇总（跨病例）
    df_class = pd.DataFrame({
        "class": [i+1 for i in range(dice_arr.shape[1])],
        "dice_mean": dice_arr.mean(axis=0),
        "dice_std": dice_arr.std(axis=0),
        "hd95_mean": hd95_arr.mean(axis=0),
        "hd95_std": hd95_arr.std(axis=0),
    })
    df_class.to_csv(os.path.join(out_dir, "verse_per_class_summary_test.csv"), index=False)

    print(f"Done. cases={len(case_names)}, skipped={skipped}")
    print(f"Outputs saved to: {out_dir}")

if __name__ == "__main__":
    main()