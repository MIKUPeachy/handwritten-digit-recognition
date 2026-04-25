# 手写数字识别系统

基于 PyTorch 和 PyQt5 的手写数字识别应用。

## 项目结构

- `app.py` - PyQt5 GUI 应用，支持手写识别
- `model_robust.pth` - 训练好的模型权重
- `tests/test_core.py` - 单元测试代码

## 环境依赖

```bash
pip install torch torchvision PyQt5 pillow scipy numpy pytest
```

## 运行应用

```bash
python app.py
```

## 使用说明

1. 在画布上书写一个数字（0-9）
2. 点击"识别"按钮进行预测
3. 点击"清空"按钮重置画布

## 输入验证

应用已内置以下输入验证：
- 空白画布检测 - 未书写内容时提示
- 无效输入检测 - 书写内容不清晰时提示
- 多数字检测 - 书写多个数字时提示

## 模型架构

CNN 模型，包含：
- 3 个卷积层（带 BatchNorm）
- 3 个池化层
- Dropout 正则化
- 2 个全连接层

## 测试

运行所有测试：
```bash
python -m pytest tests/test_core.py -v
```

查看详细报告：
```bash
python -m pytest tests/test_core.py -v --tb=short
```

测试覆盖：
- 单元测试（CNN模型、质心计算、图像处理）
- 功能测试（正常场景、异常场景、边界场景）
- 性能测试（推理耗时）
- 鲁棒性测试（模型损坏、内存稳定性）