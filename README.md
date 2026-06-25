# 基于 YOLOv11 的航拍行人与车辆检测

基于 [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics) 和航拍视角数据集（VisDrone 类），实现无人机俯视场景下的行人与车辆检测。本项目包含从 **数据类别重映射 → 训练 → 推理（图片/视频/摄像头）** 的完整流程。

> 本项目为深圳大学《人工智能》课程实验作品。

![检测效果](results/result_aerial.jpg)

---

## 目标类别

原始数据集包含 12 个细分类别，本项目将其重映射为 2 大类：

| ID | 类别 | 由哪些原始类别合并而来 | 可视化颜色 |
| --- | --- | --- | --- |
| 0 | pedestrian（行人） | pedestrian、people | 绿色 |
| 1 | vehicle（车辆） | car、bus、truck、van、bicycle、motor、tricycle、awning-tricycle | 橙色 |

> 原始类别中的 `ignored regions`、`others` 在重映射时被丢弃。

---

## 项目结构

```
yolov11-aerial-detection/
├── README.md                  # 项目说明
├── requirements.txt           # 依赖清单
├── .gitignore                 # 忽略数据集/权重等大文件
├── scripts/
│   ├── remap_classes.py       # 12 类 → 2 类 重映射 + 生成 data.yaml
│   ├── train.py               # 模型训练
│   └── infer.py               # 推理（图片/视频/摄像头自动识别）
├── results/
│   ├── test_image.jpg         # 测试图片示例
│   └── result_aerial.jpg      # 推理结果示例
└── docs/                      # 实验报告等文档（可选）
```

> 注意：`datasets/`（数据集）、`runs/`（训练日志）、`*.pt`（模型权重）体积较大，已在 `.gitignore` 中排除，不会上传到仓库。

---

## 快速开始

> ⚠️ **重要**：脚本中的路径均为相对于**项目根目录**的相对路径，请始终在项目根目录下运行（即 `python scripts/xxx.py`），不要进入 `scripts/` 文件夹内部运行。

### 1. 创建环境并安装依赖

```bash
conda create -n yolo11 python=3.10 -y
conda activate yolo11
pip install -r requirements.txt
```

### 2. 准备数据集

本项目使用 [Roboflow Universe](https://universe.roboflow.com/) 上的航拍视角行人车辆数据集（含 12 个原始类别）。推荐数据集：

- [aerial-person-detection](https://universe.roboflow.com/aerial-person-detection/aerial-person-detection) —— 俯视/无人机视角的行人与多类车辆数据集

在 Roboflow 数据集页面选择 **YOLOv11** 格式下载（show download code），将解压后的数据放置在 `datasets/aerial-person/` 下，目录结构如下：

```
datasets/aerial-person/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

### 3. 类别重映射

将原始 12 类标注重映射为 `pedestrian` / `vehicle` 两大类，并自动生成 `data.yaml`：

```bash
python scripts/remap_classes.py
```

完成后在 `datasets/remapped/` 下生成重映射后的数据集与 `data.yaml`。

---

## 训练

```bash
python scripts/train.py
```

主要训练配置（在 `scripts/train.py` 顶部修改）：

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `MODEL` | 预训练权重 | yolo11s.pt |
| `EPOCHS` | 训练轮数 | 20 |
| `IMG_SIZE` | 输入图像尺寸 | 640 |
| `BATCH_SIZE` | 批大小（显存不足可调小） | 4 |
| `DEVICE` | GPU 编号或 `cpu` | 0 |

训练采用了针对航拍小目标的数据增强策略：Mosaic、Copy-Paste、随机缩放/翻转/旋转、HSV 扰动等。

训练结果保存在 `runs/train/aerial_ped_vehicle/`：

| 文件 | 说明 |
| --- | --- |
| `weights/best.pt` | 验证集最优模型 |
| `weights/last.pt` | 最后一轮模型 |
| `results.png` | 训练曲线 |
| `confusion_matrix.png`、`PR_curve.png` | 可视化图表 |

### 训练结果展示

训练曲线（20 轮）：

![训练曲线](results/training_curves.png)

混淆矩阵：

![混淆矩阵](results/confusion_matrix.png)

验证集预测效果（航拍俯视场景下行人与车辆均能准确检测）：

![验证集预测](results/val_batch_pred.jpg)

---

## 推理

`infer.py` 会**自动递归查找最新的训练权重**（best.pt 优先），并根据输入类型自动选择推理模式（图片 / 视频 / 摄像头）。

```bash
# 默认对 test_image.jpg 推理（在 infer.py 中修改 SOURCE）
python scripts/infer.py
```

在 `scripts/infer.py` 顶部修改输入源：

```python
SOURCE = "test_image.jpg"   # 图片
# SOURCE = "video.mp4"      # 视频
# SOURCE = "0"              # 摄像头
```

推理参数说明：

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `CONF_THRESH` | 置信度阈值（俯视小目标建议调低） | 0.25 |
| `IOU_THRESH` | NMS IoU 阈值 | 0.45 |
| `IMG_SIZE` | 输入尺寸（需与训练一致） | 640 |

推理结果保存在 `runs/infer/`，并在窗口中实时显示检测框、类别、置信度。

---

## 检测效果说明

模型在**航拍俯视视角**的图像上表现优异，能同时检测密集的行人与车辆（如上方效果图，车辆置信度可达 0.85+）。

需要注意的是：由于训练数据均为航拍俯视视角，模型对**地面平视视角**的图像（如普通街拍）泛化能力有限——这是深度学习模型对训练数据分布依赖性的典型体现（domain gap）。如需检测平视场景，应使用对应视角的数据集重新训练。

---

## 常见问题

**训练时 CUDA out of memory**：减小 `BATCH_SIZE`（改为 2），或降低 `IMG_SIZE`（如 512）。

**找不到数据集 / 路径错误**：确认 `data.yaml` 中的 `path` 指向正确的绝对路径；或重新运行 `remap_classes.py` 重新生成。

**Windows 多进程报错**：将训练的 `workers` 设为 0 或 2。

**推理找不到权重**：`infer.py` 会递归搜索 `runs/` 下所有 `best.pt`，确认训练已完成并生成了权重文件。

---

## 技术栈

- Python 3.10
- [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics)
- PyTorch（CUDA 加速）
- OpenCV

---

## License

本项目仅用于学习交流。
