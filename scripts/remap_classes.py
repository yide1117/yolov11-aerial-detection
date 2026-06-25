"""
remap_classes.py
把 aerial-person 数据集的12个类别重新映射为：
  0 = pedestrian（原 pedestrian / people）
  1 = vehicle   （原 bicycle / bus / car / motor / tricycle / truck / van / awning-tricycle）
  忽略：ignored regions / others

运行顺序：remap_classes.py → train.py
"""

import os
import shutil
from pathlib import Path

# ── 配置 ─────────────────────────────────────────────
SRC_ROOT = "datasets/aerial-person"
DST_ROOT = "datasets/remapped"
# ─────────────────────────────────────────────────────

# 原始类别顺序（严格按 data.yaml 里的顺序，从0开始）
SRC_CLASSES = [
    "awning-tricycle",  # 0
    "bicycle",          # 1
    "bus",              # 2
    "car",              # 3
    "ignored regions",  # 4
    "motor",            # 5
    "others",           # 6
    "pedestrian",       # 7
    "people",           # 8
    "tricycle",         # 9
    "truck",            # 10
    "van",              # 11
]

# 映射规则：原类别 → 新类别ID（None = 丢弃）
REMAP = {
    "awning-tricycle": 1,   # vehicle
    "bicycle":         1,   # vehicle
    "bus":             1,   # vehicle
    "car":             1,   # vehicle
    "ignored regions": None, # 丢弃
    "motor":           1,   # vehicle
    "others":          None, # 丢弃
    "pedestrian":      0,   # pedestrian
    "people":          0,   # pedestrian
    "tricycle":        1,   # vehicle
    "truck":           1,   # vehicle
    "van":             1,   # vehicle
}

NEW_CLASSES = ["pedestrian", "vehicle"]


def remap_label_file(src_path, dst_path):
    lines_out = []
    with open(src_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts   = line.split()
            old_id  = int(parts[0])
            old_name = SRC_CLASSES[old_id]
            new_id  = REMAP.get(old_name)
            if new_id is None:
                continue
            lines_out.append(f"{new_id} " + " ".join(parts[1:]))

    if lines_out:
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        with open(dst_path, "w") as f:
            f.write("\n".join(lines_out) + "\n")
        return True
    return False


def process_split(split):
    src_img = Path(SRC_ROOT) / split / "images"
    src_lbl = Path(SRC_ROOT) / split / "labels"
    dst_img = Path(DST_ROOT) / split / "images"
    dst_lbl = Path(DST_ROOT) / split / "labels"

    if not src_img.exists():
        print(f"  ⚠️  {split} 不存在，跳过")
        return 0

    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path in src_img.iterdir():
        if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
            continue
        lbl_path = src_lbl / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        ok = remap_label_file(str(lbl_path), str(dst_lbl / lbl_path.name))
        if ok:
            shutil.copy2(img_path, dst_img / img_path.name)
            count += 1
    print(f"  {split}: {count} 张")
    return count


def main():
    print("=" * 45)
    print("  重映射类别：12类 → pedestrian / vehicle")
    print("=" * 45)

    for split in ["train", "valid", "test"]:
        process_split(split)

    # 写新 data.yaml
    yaml_content = f"""path: {os.path.abspath(DST_ROOT)}
train: train/images
val: valid/images
test: test/images
nc: 2
names: {NEW_CLASSES}
"""
    yaml_path = Path(DST_ROOT) / "data.yaml"
    with open(yaml_path, "w") as f:
        f.write(yaml_content)

    print(f"\n✅ 完成！新数据集: {DST_ROOT}")
    print(f"   data.yaml: {yaml_path}")
    print("\n下一步：运行 train.py")


if __name__ == "__main__":
    main()
