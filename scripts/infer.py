from ultralytics import YOLO
import cv2
import os
import glob

# ─────────────────────────────────────────────
# 配置区
# ─────────────────────────────────────────────
# 自动找最新的训练权重（递归搜索，不管套几层目录）
def find_latest_weights():
    # 用 ** 递归搜索所有子目录下的 best.pt
    candidates = glob.glob("runs/**/weights/best.pt", recursive=True)
    # 如果没有 best.pt，退而求其次找 last.pt
    if not candidates:
        candidates = glob.glob("runs/**/weights/last.pt", recursive=True)
    if not candidates:
        raise FileNotFoundError(
            "找不到任何权重文件(best.pt / last.pt)\n"
            "请检查 runs/ 下是否有训练完成的结果，或重新运行 train.py"
        )
    # 按修改时间排序，取最新的
    latest = max(candidates, key=os.path.getmtime)
    return latest

MODEL_PATH = find_latest_weights()
print(f"使用权重: {MODEL_PATH}")

CONF_THRESH = 0.25    # ⬇ 降低阈值：俯视小目标置信度天然偏低
IOU_THRESH  = 0.45
IMG_SIZE    = 640    # 与训练保持一致
DEVICE      = 0       # 没有GPU填 'cpu'
SOURCE      = "test_image.jpg"
SAVE_DIR    = "runs/infer"
# ─────────────────────────────────────────────

CLASS_COLORS = {
    "vehicle":    (0, 200, 255),   # 橙色
    "pedestrian": (0, 255, 100),   # 绿色
}
DEFAULT_COLOR = (200, 200, 200)


def draw_boxes(frame, results):
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf    = float(box.conf[0])
        cls_id  = int(box.cls[0])
        label   = results[0].names[cls_id]
        color   = CLASS_COLORS.get(label.lower(), DEFAULT_COLOR)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    return frame


def count_detections(results):
    names  = results[0].names
    counts = {}
    for cls_id in results[0].boxes.cls.tolist():
        name = names[int(cls_id)]
        counts[name] = counts.get(name, 0) + 1
    return counts


def infer_image(model, source):
    results = model(source, conf=CONF_THRESH, iou=IOU_THRESH, imgsz=IMG_SIZE)
    frame   = cv2.imread(source)
    frame   = draw_boxes(frame, results)

    os.makedirs(SAVE_DIR, exist_ok=True)
    out_path = os.path.join(SAVE_DIR, os.path.basename(source))
    cv2.imwrite(out_path, frame)

    counts = count_detections(results)
    print(f"✅ 图片已保存: {out_path}")
    print(f"📊 检测结果: {counts}")
    total = sum(counts.values())
    print(f"   总计检测到 {total} 个目标")

    # 缩放显示（图片太大时自动缩小）
    h, w = frame.shape[:2]
    scale = min(1.0, 1200 / max(h, w))
    disp  = cv2.resize(frame, (int(w * scale), int(h * scale)))
    cv2.imshow("Result", disp)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def infer_video(model, source):
    is_webcam = isinstance(source, int) or str(source).isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)

    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频源: {source}")

    os.makedirs(SAVE_DIR, exist_ok=True)
    save_name = "webcam_output.mp4" if is_webcam else os.path.basename(str(source))
    out_path  = os.path.join(SAVE_DIR, save_name)
    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    fps       = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer    = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    print("按 Q 退出推理")
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=CONF_THRESH, iou=IOU_THRESH,
                        imgsz=IMG_SIZE, verbose=False)
        frame   = draw_boxes(frame, results)
        writer.write(frame)

        counts = count_detections(results)
        info   = "  ".join([f"{k}:{v}" for k, v in counts.items()])
        cv2.putText(frame, f"Frame {frame_idx}  {info}", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        scale = min(1.0, 1200 / max(h, w))
        disp  = cv2.resize(frame, (int(w * scale), int(h * scale)))
        cv2.imshow("YOLOv11 Aerial Detection", disp)
        frame_idx += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"✅ 视频已保存: {out_path}")


def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"找不到权重文件: {MODEL_PATH}\n请先运行 train.py 完成训练"
        )

    print(f"🔍 加载模型: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    source = SOURCE
    if source == "0" or source == 0:
        print("📷 摄像头推理")
        infer_video(model, 0)
    elif os.path.isfile(str(source)):
        ext = os.path.splitext(str(source))[1].lower()
        if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            print(f"🖼  图片推理: {source}")
            infer_image(model, source)
        else:
            print(f"🎬 视频推理: {source}")
            infer_video(model, source)
    else:
        print(f"🌐 流推理: {source}")
        infer_video(model, source)


if __name__ == "__main__":
    main()