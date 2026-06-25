from ultralytics import YOLO
import os

# ─────────────────────────────────────────────
# 配置区
# ─────────────────────────────────────────────
DATA_YAML   = "datasets/remapped/data.yaml"
MODEL       = "yolo11s.pt"
EPOCHS      = 20
IMG_SIZE    = 640
BATCH_SIZE  = 4        # 显存不足改 4
PROJECT     = "runs/train"
EXP_NAME    = "aerial_ped_vehicle"
DEVICE      = 0        # 没有GPU填 'cpu'
# ─────────────────────────────────────────────

def main():
    if not os.path.exists(DATA_YAML):
        raise FileNotFoundError(
            f"找不到 {DATA_YAML}\n请先运行 remap_classes.py"
        )

    print("=" * 55)
    print(f"  模型     : {MODEL}")
    print(f"  数据集   : {DATA_YAML}")
    print(f"  Epochs   : {EPOCHS}")
    print(f"  图片尺寸 : {IMG_SIZE}")
    print(f"  Batch    : {BATCH_SIZE}")
    print("=" * 55)

    model = YOLO(MODEL)

    model.train(
        data       = DATA_YAML,
        epochs     = EPOCHS,
        imgsz      = IMG_SIZE,
        batch      = BATCH_SIZE,
        project    = PROJECT,
        name       = EXP_NAME,
        device     = DEVICE,
        patience   = 20,
        mosaic     = 1.0,
        copy_paste = 0.3,
        scale      = 0.9,
        fliplr     = 0.5,
        flipud     = 0.3,
        degrees    = 15,
        hsv_h      = 0.015,
        hsv_s      = 0.7,
        hsv_v      = 0.4,
        save       = True,
        plots      = True,
        verbose    = True,
    )

    print("\n✅ 训练完成！")
    print(f"最佳模型: {PROJECT}/{EXP_NAME}/weights/best.pt")

    print("\n📊 验证中...")
    metrics = model.val()
    print(f"mAP50    : {metrics.box.map50:.4f}")
    print(f"mAP50-95 : {metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
