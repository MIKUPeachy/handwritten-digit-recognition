import torch
import torch.nn as nn
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QLabel, QPushButton, QFrame, QMessageBox,
                             QSlider, QComboBox)
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtGui import QPixmap, QPainter, QPen, QImage
from PIL import Image, ImageFilter
import torchvision.transforms as transforms
from scipy import ndimage


def center_of_mass(arr):
    """计算数组质心，用于将数字精确居中（与MNIST预处理一致）"""
    total = arr.sum()
    if total == 0:
        return (arr.shape[0] // 2, arr.shape[1] // 2)
    y_indices, x_indices = np.indices(arr.shape)
    cy = (y_indices * arr).sum() / total
    cx = (x_indices * arr).sum() / total
    return (cy, cx)


class CNN(nn.Module):
    """与 train_robust.py 一致的模型架构（含BatchNorm，三池化层）"""
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        self.fc1 = nn.Linear(64 * 3 * 3, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.bn2(self.conv2(x))))
        x = self.pool(torch.relu(self.bn3(self.conv3(x))))
        x = x.view(-1, 64 * 3 * 3)
        x = self.dropout(torch.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class DrawingCanvas(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.canvas_size = 280
        self.setFixedSize(self.canvas_size, self.canvas_size)
        self.setStyleSheet("background-color: white; border: 2px solid #ccc;")
        self.pixmap = QPixmap(self.canvas_size, self.canvas_size)
        self.pixmap.fill(Qt.white)
        self.last_point = QPoint()
        self.brush_size = 20
        # 笔画回退功能
        self.stroke_history = []  # 存储每笔的状态
        self.max_history = 20  # 最多保存20步

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self.pixmap)

    def mousePressEvent(self, event):
        # 保存当前状态用于回退
        self.save_stroke_state()
        self.last_point = event.pos()

    def save_stroke_state(self):
        """保存当前笔画状态"""
        self.stroke_history.append(self.pixmap.copy())
        if len(self.stroke_history) > self.max_history:
            self.stroke_history.pop(0)

    def undo(self):
        """回退到上一步"""
        if self.stroke_history:
            self.pixmap = self.stroke_history.pop()
            self.update()

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            painter = QPainter(self.pixmap)
            pen = QPen(Qt.black, self.brush_size, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(self.last_point, event.pos())
            self.last_point = event.pos()
            self.update()

    def clear(self):
        self.pixmap.fill(Qt.white)
        self.stroke_history = []  # 清除历史记录
        self.update()

    def set_brush_size(self, size):
        """设置画笔粗细"""
        self.brush_size = size

    def get_image(self):
        # 获取图像
        img = self.pixmap.toImage()
        img = img.convertToFormat(QImage.Format_Grayscale8)
        size = self.canvas_size
        ptr = img.bits()
        ptr.setsize(size * size)
        arr = np.array(ptr).reshape(size, size)

        # ★ 关键修复：反转颜色！
        # 画布是黑字白底（数字=0，背景=255），MNIST是白字黑底（数字=255，背景=0）
        arr = 255 - arr

        # 找边界（阈值过滤噪声）
        threshold = 30
        digit_pixels = np.where(arr > threshold)
        if len(digit_pixels[0]) == 0:
            return Image.fromarray(np.zeros((28, 28), dtype=np.uint8))

        y_min, y_max = digit_pixels[0].min(), digit_pixels[0].max()
        x_min, x_max = digit_pixels[1].min(), digit_pixels[1].max()

        # 裁剪（加padding）
        padding = 20
        y_min = max(0, y_min - padding)
        y_max = min(size - 1, y_max + padding)
        x_min = max(0, x_min - padding)
        x_max = min(size - 1, x_max + padding)

        cropped = arr[y_min:y_max+1, x_min:x_max+1]

        # 保持宽高比，resize较长边为20（与MNIST预处理一致）
        pil_cropped = Image.fromarray(cropped, mode='L')
        w, h = pil_cropped.size
        if w >= h:
            new_w = 20
            new_h = max(1, int(h * 20 / w))
        else:
            new_h = 20
            new_w = max(1, int(w * 20 / h))
        pil_cropped = pil_cropped.resize((new_w, new_h), Image.LANCZOS)

        # 计算质心
        cropped_arr = np.array(pil_cropped, dtype=np.float32)
        cy, cx = center_of_mass(cropped_arr)

        # 放入28x28，用质心居中（与MNIST预处理一致）
        result = np.zeros((28, 28), dtype=np.uint8)
        start_y = int(14 - cy)
        start_x = int(14 - cx)

        # 处理边界溢出裁剪
        src_y = max(0, -start_y)
        src_x = max(0, -start_x)
        dst_y = max(0, start_y)
        dst_x = max(0, start_x)
        copy_h = min(new_h - src_y, 28 - dst_y)
        copy_w = min(new_w - src_x, 28 - dst_x)

        if copy_h > 0 and copy_w > 0:
            result[dst_y:dst_y+copy_h, dst_x:dst_x+copy_w] = \
                np.array(pil_cropped)[src_y:src_y+copy_h, src_x:src_x+copy_w]

        # 高斯模糊，使手写笔迹更接近MNIST的平滑风格
        result_pil = Image.fromarray(result, mode='L')
        result_pil = result_pil.filter(ImageFilter.GaussianBlur(radius=1.0))

        return result_pil


class DigitRecognizer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("手写数字识别")
        self.setFixedSize(450, 650)
        self.setStyleSheet("background-color: #f5f5f5;")

        # 加载模型（使用含BatchNorm的robust模型）
        self.model = CNN()
        self.model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
        self.model.eval()

        # 主窗口部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(20, 10, 20, 20)

        # 画布
        self.canvas = DrawingCanvas()
        layout.addWidget(self.canvas, alignment=Qt.AlignCenter)

        # 按钮
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(20)

        self.predict_btn = QPushButton("识别")
        self.predict_btn.setFixedSize(80, 40)
        self.predict_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 16px;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #45a049; }
        """)
        self.predict_btn.clicked.connect(self.predict)

        self.clear_btn = QPushButton("清空")
        self.clear_btn.setFixedSize(80, 40)
        self.clear_btn.setStyleSheet("""
            QPushButton {
                background-color: #f44336;
                color: white;
                font-size: 16px;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #da190b; }
        """)
        self.clear_btn.clicked.connect(self.clear_canvas)

        self.undo_btn = QPushButton("回退")
        self.undo_btn.setFixedSize(80, 40)
        self.undo_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                font-size: 16px;
                border: none;
                border-radius: 5px;
            }
            QPushButton:hover { background-color: #1976D2; }
        """)
        self.undo_btn.clicked.connect(self.undo_stroke)

        btn_layout.addWidget(self.predict_btn, alignment=Qt.AlignCenter)
        btn_layout.addWidget(self.clear_btn, alignment=Qt.AlignCenter)
        btn_layout.addWidget(self.undo_btn, alignment=Qt.AlignCenter)
        layout.addLayout(btn_layout)

        # 画笔粗细调节
        brush_layout = QHBoxLayout()
        brush_layout.setSpacing(10)

        brush_label = QLabel("画笔粗细:")
        brush_label.setStyleSheet("font-size: 14px;")
        brush_layout.addWidget(brush_label)

        self.brush_slider = QSlider(Qt.Horizontal)
        self.brush_slider.setMinimum(5)
        self.brush_slider.setMaximum(50)
        self.brush_slider.setValue(20)
        self.brush_slider.setFixedSize(150, 30)
        self.brush_slider.setStyleSheet("""
            QSlider::groove:horizontal {
                border: 1px solid #999;
                height: 8px;
                background: white;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #2196F3;
                border: 1px solid #5c5c5c;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
        """)
        self.brush_slider.valueChanged.connect(self.on_brush_size_changed)
        brush_layout.addWidget(self.brush_slider)

        self.brush_size_label = QLabel("20")
        self.brush_size_label.setStyleSheet("font-size: 14px; min-width: 30px;")
        brush_layout.addWidget(self.brush_size_label)

        brush_layout.addStretch()
        layout.addLayout(brush_layout)

        # 结果
        self.result_label = QLabel("请书写数字")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 28px; font-weight: bold; color: #666;")
        layout.addWidget(self.result_label)

        # 概率条
        self.prob_labels = []
        self.prob_bars = []
        colors = ['#ff6600', '#ff9900', '#ffcc00', '#ccff00', '#00ff66',
                 '#00ffcc', '#00ccff', '#0066ff', '#6600ff', '#cc00ff']
        self.colors = colors

        for i in range(10):
            row = QHBoxLayout()
            row.setSpacing(5)

            label = QLabel(f"{i}:")
            label.setFixedSize(25, 20)
            label.setStyleSheet("font-size: 12px;")
            row.addWidget(label)

            prob_bar = QFrame()
            prob_bar.setFixedSize(200, 18)
            prob_bar.setStyleSheet("background-color: #eee; border-radius: 3px;")
            self.prob_bars.append(prob_bar)
            row.addWidget(prob_bar)

            prob_label = QLabel("0%")
            prob_label.setFixedSize(50, 20)
            prob_label.setStyleSheet("font-size: 11px;")
            self.prob_labels.append(prob_label)
            row.addWidget(prob_label)

            layout.addLayout(row)

    def clear_canvas(self):
        self.canvas.clear()
        self.result_label.setText("请书写数字")
        self.result_label.setStyleSheet("font-size: 28px; font-weight: bold; color: #666;")
        for prob_label in self.prob_labels:
            prob_label.setText("0%")
            prob_label.setStyleSheet("font-size: 11px; background: transparent;")

    def undo_stroke(self):
        """回退笔画"""
        self.canvas.undo()
        self.result_label.setText("请书写数字")
        self.result_label.setStyleSheet("font-size: 28px; font-weight: bold; color: #666;")
        for prob_label in self.prob_labels:
            prob_label.setText("0%")
            prob_label.setStyleSheet("font-size: 11px; background: transparent;")

    def on_brush_size_changed(self, value):
        """画笔粗细改变回调"""
        self.canvas.set_brush_size(value)
        self.brush_size_label.setText(str(value))

    def predict(self):
        # 获取图像 (已反色并resize)
        pil_img = self.canvas.get_image()

        # 检查画布是否为空（用户未书写任何数字）
        arr = np.array(pil_img)
        if arr.sum() == 0:
            QMessageBox.warning(
                self,
                "输入为空",
                "请在画布上书写一个数字后再进行识别",
                QMessageBox.Ok
            )
            return

        # 检查有效像素数量（排除噪声）
        valid_pixels = np.count_nonzero(arr)
        if valid_pixels < 10:  # 像素太少，视为无效输入
            QMessageBox.warning(
                self,
                "输入无效",
                "请书写一个清晰的数字",
                QMessageBox.Ok
            )
            return

        # 检查是否写了多个数字（连通区域检测）
        binary_img = (arr > 30).astype(int)
        labeled, num_features = ndimage.label(binary_img)
        if num_features > 1:
            QMessageBox.warning(
                self,
                "输入多个数字",
                "请只书写一个数字，多个数字无法识别",
                QMessageBox.Ok
            )
            return

        # 转换为 tensor 并归一化到 [-1, 1]
        arr = np.array(pil_img).astype('float32') / 255.0
        arr = (arr - 0.5) / 0.5  # 和训练时一致的归一化
        img_tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            output = self.model(img_tensor)
            probabilities = torch.softmax(output, dim=1)[0].numpy()
            prediction = output.argmax(1).item()

        # 显示结果
        self.result_label.setText(f"识别结果: {prediction}")
        self.result_label.setStyleSheet(f"font-size: 28px; font-weight: bold; color: {self.colors[prediction]};")

        # 显示概率
        for i, (prob_bar, prob_label) in enumerate(zip(self.prob_bars, self.prob_labels)):
            prob = probabilities[i] * 100
            prob_label.setText(f"{prob:.1f}%")
            bar_width = int(prob * 2)
            bar_style = f"background-color: {self.colors[i]}; border-radius: 3px; width: {bar_width}px; max-width: 200px; height: 18px;"
            prob_bar.setStyleSheet(bar_style)


if __name__ == '__main__':
    app = QApplication([])
    window = DigitRecognizer()
    window.show()
    app.exec_()