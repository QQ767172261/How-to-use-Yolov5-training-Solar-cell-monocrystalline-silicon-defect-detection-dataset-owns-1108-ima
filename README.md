![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b1f0850347cc484b87bef6458ae45bf3.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/075f2273d67846829f851877f76e9cb4.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/37aeb80e18b046a7b8223e744190ad64.png)
如何使用YOLOv5进行太阳能电池片单晶硅缺陷检测，并提供详细的训练代码和数据集准备步骤。假设你已经有一个包含1108张图片的数据集，并且这些图片已经标注了YOLO格式的标签，且已经分好训练集和验证集。

项目结构
深色版本
solar_panel_defect_detection/
├── dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
├── weights/
│   └── yolov5s.pt
├── src/
│   ├── train.py
│   ├── predict.py
│   ├── utils.py
│   ├── ui/
│   │   └── main_window.ui
├── requirements.txt
└── README.md
1. 安装依赖
首先，确保你已经安装了必要的库。创建一个requirements.txt文件，内容如下：

深色版本
opencv-python
numpy
pillow
PyQt5
torch
torchvision
pyyaml
然后，使用以下命令安装依赖：

bash
深色版本
pip install -r requirements.txt
2. 数据集准备
确保你的数据集已经按照以下结构组织：

深色版本
dataset/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
每个文件夹中包含对应的图像文件和标签文件。确保所有图像文件都是.jpg格式，而标签文件是.txt格式（YOLO格式），并且它们的名字与对应的图像文件相同。

3. 数据集配置文件
创建一个数据集配置文件（如solar_panel_dataset.yaml），该文件定义了数据集的基本信息，包括路径、类别等。示例配置如下：

![yaml](https://i-blog.csdnimg.cn/direct/0e037978e7224f6aac3edf3caee68425.png)

深色版本
# 训练和验证的数据集路径
train: dataset/images/train
val: dataset/images/val

# 标签路径
labels_train: dataset/labels/train
labels_val: dataset/labels/val

# 类别名称
names:
  0: 缺陷1
  1: 缺陷2
  2: 缺陷3
  3: 缺陷4
  4: 缺陷5

# 类别数量
nc: 5
4. 训练代码
4.1 train.py
这是训练模型的主程序文件。

python
深色版本
import torch
from models.experimental import attempt_load
from utils.datasets import LoadImagesAndLabels
from utils.general import check_img_size, non_max_suppression, scale_coords, xyxy2xywh
from utils.torch_utils import select_device, time_synchronized

def train():
    # 定义路径
    dataset_config = "solar_panel_dataset.yaml"
    model_config = "models/yolov5s.yaml"
    pretrained_weights = "weights/yolov5s.pt"
    output_dir = "runs/train/exp"

    # 选择设备
    device = select_device('')

    # 加载模型
    model = attempt_load(pretrained_weights, map_location=device)

    # 加载数据集
    from utils.datasets import create_dataloader
    with open(dataset_config, 'r') as f:
        data_dict = yaml.safe_load(f)
    train_loader, dataset = create_dataloader(data_dict['train'], imgsz=600, batch_size=16, augment=True, hyp=None, rect=False, cache=False, single_cls=False, stride=int(model.stride.max()), pad=0.0, image_weights=False, quad=False, prefix='')

    # 训练参数
    epochs = 200
    batch_size = 16
    imgsz = 600

    # 训练模型
    from train import train_one_epoch
    for epoch in range(epochs):
        train_one_epoch(model, train_loader, device, epoch, epochs, batch_size, imgsz, hyp=None, accumulate=1, verbose=True, tb_writer=None, wandb_logger=None, dataloader=None, optimizer=None, scheduler=None, ema=None, scaler=None, compute_loss=None)

if __name__ == "__main__":
    train()
5. 模型评估
训练完成后，可以通过验证集来评估模型的性能。YOLOv5提供了方便的命令来进行模型评估：

bash
深色版本
python detect.py --weights runs/train/exp/weights/best.pt --source dataset/images/val --img 600 --conf 0.25 --iou 0.45 --save-txt --save-conf
6. 模型推理
你可以使用训练好的模型进行推理，检测新的图像中的目标。示例命令如下：

bash
深色版本
python detect.py --weights runs/train/exp/weights/best.pt --source path/to/your/image.jpg --img 600 --conf 0.25 --iou 0.45
7. UI设计
7.1 使用Qt Designer设计UI
使用Qt Designer设计一个简单的UI界面，包含图片检测、视频检测和摄像头实时检测的功能。保存为ui/main_window.ui。

7.2 转换UI文件
使用pyuic5工具将.ui文件转换为Python代码：

bash
深色版本
pyuic5 -x ui/main_window.ui -o src/ui_main_window.py
8. 主程序代码
8.1 main.py
这是主程序文件，负责启动UI并处理用户输入。

python
深色版本
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.datasets import letterbox
from src.ui_main_window import Ui_MainWindow

# 加载模型
model = attempt_load('weights/best.pt', map_location='cpu')
model.eval()

class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.setupUi(self)
        self.initUI()

    def initUI(self):
        self.btn_image.clicked.connect(self.open_image)
        self.btn_video.clicked.connect(self.open_video)
        self.btn_camera.clicked.connect(self.open_camera)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.cap = None

    def open_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开图片", "", "Image Files (*.jpg *.png)")
        if file_path:
            image = cv2.imread(file_path)
            result_image = predict_image(model, image)
            self.show_image(result_image)

    def open_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "打开视频", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.cap = cv2.VideoCapture(file_path)
            self.timer.start(30)

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            result_frame = predict_image(model, frame)
            self.show_image(result_frame)
        else:
            self.timer.stop()
            self.cap.release()
            QMessageBox.warning(self, "警告", "视频结束或无法读取帧")

    def show_image(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, ch = image.shape
        bytes_per_line = ch * w
        q_image = QImage(image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_image)
        self.label_image.setPixmap(pixmap)
        self.label_image.setScaledContents(True)

    def closeEvent(self, event):
        if self.cap is not None:
            self.cap.release()
        self.timer.stop()
        event.accept()

def predict_image(model, image):
    img_size = 600
    img = letterbox(image, new_shape=img_size)[0]
    img = img[:, :, ::-1].transpose(2, 0, 1)  # BGR to RGB, to 3x416x416
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to('cpu').float() / 255.0  # 0 - 255 to 0.0 - 1.0
    img = img.unsqueeze(0)

    with torch.no_grad():
        pred = model(img)[0]

    pred = non_max_suppression(pred, conf_thres=0.25, iou_thres=0.45)

    for i, det in enumerate(pred):  # detections per image
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], image.shape).round()

            for *xyxy, conf, cls in reversed(det):
                label = f'{class_names[int(cls)]} {conf:.2f}'
                plot_one_box(xyxy, image, label=label, color=(0, 255, 0), line_thickness=2)

    return image

def plot_one_box(x, img, color=None, label=None, line_thickness=None):
    tl = line_thickness or round(0.002 * (img.shape[0] + img.shape[1]) / 2) + 1  # line thickness
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(img, c1, c2, color, thickness=tl, lineType=cv2.LINE_AA)
    if label:
        tf = max(tl - 1, 1)  # font thickness
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(img, c1, c2, color, -1, cv2.LINE_AA)  # filled
        cv2.putText(img, label, (c1[0], c1[1] - 2), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
9. 详细注释
train.py
导入库：导入必要的库，包括torch、yaml、models.experimental、utils.datasets、utils.general、utils.torch_utils。
定义路径：定义数据集配置文件、模型配置文件、预训练权重和输出目录。
选择设备：使用select_device函数选择训练设备（CPU或GPU）。
加载模型：使用attempt_load函数加载预训练的YOLOv5s模型。
加载数据集：使用create_dataloader函数创建训练数据加载器。
训练参数：定义训练参数，包括训练轮数、批量大小、图像尺寸等。
训练模型：使用train_one_epoch函数进行模型训练。
main.py
导入库：导入必要的库，包括PyQt5、OpenCV、NumPy、models.experimental、utils.general、utils.datasets。
加载模型：使用attempt_load函数加载训练好的权重，并设置模型为评估模式。
初始化UI：定义MainWindow类，继承自QMainWindow和Ui_MainWindow，并在构造函数中调用setupUi方法初始化UI。
连接信号和槽：连接按钮的点击事件到相应的槽函数。
打开图片：定义open_image方法，选择图片文件并进行缺陷检测，结果显示在UI界面上。
打开视频：定义open_video方法，选择视频文件并进行缺陷检测，结果显示在UI界面上。
打开摄像头：定义open_camera方法，使用摄像头进行实时缺陷检测，结果显示在UI界面上。
更新帧：定义update_frame方法，定时读取摄像头帧并进行缺陷检测，结果显示在UI界面上。
显示图像：定义show_image方法，将检测结果图像显示在UI界面上。
关闭事件：定义closeEvent方法，释放摄像头资源并停止定时器。
utils.py
定义类别名称：定义类别名称。
预测图像：定义一个函数predict_image，用于对单张图像进行缺陷检测，并在图像上绘制检测框和标签。
绘制检测框：定义一个函数plot_one_box，用于在图像上绘制检测框和标签。
