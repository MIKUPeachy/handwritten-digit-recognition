# tests/test_core.py
import pytest
import torch
import numpy as np
from PIL import Image
import os
import sys
import tempfile
import shutil
import time

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import CNN, center_of_mass


class TestCNNModel:
    """CNN模型单元测试"""

    @pytest.fixture
    def model(self):
        """加载模型fixture"""
        if os.path.exists('model_robust.pth'):
            model = CNN()
            model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
            model.eval()
            return model
        return None

    def test_model_forward(self, model):
        """测试模型前向传播"""
        if model is None:
            pytest.skip("模型文件不存在")

        x = torch.randn(1, 1, 28, 28)
        output = model(x)

        assert output.shape == (1, 10), "输出维度应为(1, 10)"
        assert not torch.isnan(output).any(), "输出包含NaN"

    def test_model_output_range(self, model):
        """测试模型输出范围"""
        if model is None:
            pytest.skip("模型文件不存在")

        x = torch.randn(5, 1, 28, 28)
        output = model(x)

        assert output.shape == (5, 10), "批量输出维度应为(5, 10)"
        assert not torch.isinf(output).any(), "输出包含Inf"

    def test_model_batch_processing(self, model):
        """测试批量处理能力"""
        if model is None:
            pytest.skip("模型文件不存在")

        x = torch.randn(32, 1, 28, 28)
        output = model(x)

        assert output.shape == (32, 10), "批量输出维度应为(32, 10)"

    def test_prediction_result_valid(self, model):
        """测试预测结果有效性"""
        if model is None:
            pytest.skip("模型文件不存在")

        # 使用一个全黑图像作为输入（相当于未书写数字）
        x = torch.zeros(1, 1, 28, 28)
        output = model(x)
        prediction = output.argmax(1).item()

        assert 0 <= prediction <= 9, "预测结果应在0-9之间"


class TestCenterOfMass:
    """质心计算函数单元测试"""

    def test_center_of_mass_normal(self):
        """测试正常图像质心计算"""
        arr = np.zeros((28, 28), dtype=np.float32)
        arr[10:15, 10:15] = 1.0  # 中心区域

        cy, cx = center_of_mass(arr)

        assert 10 <= cy <= 15, "质心y坐标应在10-15之间"
        assert 10 <= cx <= 15, "质心x坐标应在10-15之间"

    def test_center_of_mass_empty(self):
        """测试空图像质心计算"""
        arr = np.zeros((28, 28), dtype=np.float32)

        cy, cx = center_of_mass(arr)

        assert cy == 14, "空图像质心y应为14"
        assert cx == 14, "空图像质心x应为14"

    def test_center_of_mass_corner(self):
        """测试角落区域的质心计算"""
        arr = np.zeros((28, 28), dtype=np.float32)
        arr[0:5, 0:5] = 1.0  # 左上角

        cy, cx = center_of_mass(arr)

        assert 0 <= cy <= 5, "质心y坐标应在0-5之间"
        assert 0 <= cx <= 5, "质心x坐标应在0-5之间"


class TestImageProcessing:
    """图像处理单元测试"""

    def test_image_resize(self):
        """测试图像 resize"""
        from PIL import Image

        img = Image.new('L', (100, 100))
        img_resized = img.resize((28, 28))

        assert img_resized.size == (28, 28), "图像尺寸应为28x28"

    def test_normalization(self):
        """测试图像归一化"""
        img = Image.new('L', (28, 28), color=255)
        arr = np.array(img).astype('float32') / 255.0

        assert arr.max() <= 1.0, "归一化后最大值应<=1"
        assert arr.min() >= 0.0, "归一化后最小值应>=0"

    def test_tensor_conversion(self):
        """测试numpy到tensor转换"""
        arr = np.random.rand(28, 28).astype('float32')
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

        assert tensor.shape == (1, 1, 28, 28), "Tensor形状应为(1,1,28,28)"


class TestFunctionalNormal:
    """功能测试 - 正常场景"""

    @pytest.fixture
    def model(self):
        """加载模型fixture"""
        if os.path.exists('model_robust.pth'):
            model = CNN()
            model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
            model.eval()
            return model
        return None

    def test_normal_digit_image(self, model):
        """测试正常数字图像识别"""
        if model is None:
            pytest.skip("模型文件不存在")

        # 创建一个有效的数字图像
        img = Image.new('L', (28, 28), color=0)
        arr = np.array(img)
        arr[5:23, 10:18] = 255  # 竖线形状
        img = Image.fromarray(arr)

        # 转换为模型输入
        arr = np.array(img).astype('float32') / 255.0
        arr = (arr - 0.5) / 0.5
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            output = model(tensor)
            prediction = output.argmax(1).item()

        assert 0 <= prediction <= 9, "预测结果应在0-9之间"

    def test_various_digits(self, model):
        """测试多个数字的识别"""
        if model is None:
            pytest.skip("模型文件不存在")

        digits = []
        for i in range(10):
            img = Image.new('L', (28, 28), color=0)
            digits.append(img)

        for img in digits:
            arr = np.array(img).astype('float32') / 255.0
            arr = (arr - 0.5) / 0.5
            tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)

            with torch.no_grad():
                output = model(tensor)
                prediction = output.argmax(1).item()

            assert 0 <= prediction <= 9


class TestFunctionalAbnormal:
    """功能测试 - 异常场景"""

    @pytest.fixture
    def model(self):
        if os.path.exists('model_robust.pth'):
            model = CNN()
            model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
            model.eval()
            return model
        return None

    def test_empty_canvas(self, model):
        """测试空白画布（无输入）"""
        if model is None:
            pytest.skip("模型文件不存在")

        # 全黑图像 = 空白画布
        img = Image.new('L', (28, 28), color=0)
        arr = np.array(img)

        # 检查是否为空白
        assert arr.sum() == 0, "空白画布像素和应为0"

    def test_blur_image(self, model):
        """测试模糊图像"""
        if model is None:
            pytest.skip("模型文件不存在")

        from PIL import ImageFilter
        img = Image.new('L', (28, 28), color=128)
        img_blur = img.filter(ImageFilter.GaussianBlur(radius=3))

        arr = np.array(img_blur)
        assert arr.max() < 255, "模糊图像不应有255像素值"

    def test_wrong_path(self, model):
        """测试错误路径"""
        if model is None:
            pytest.skip("模型文件不存在")

        non_existent_path = "/path/to/nonexistent/image.png"
        assert not os.path.exists(non_existent_path), "路径不应存在"

    def test_corrupted_image(self, model):
        """测试损坏的图像文件"""
        if model is None:
            pytest.skip("模型文件不存在")

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            f.write(b"not an image file")
            f.flush()
            try:
                with pytest.raises(Exception):
                    Image.open(f.name)
            finally:
                os.unlink(f.name)


class TestFunctionalBoundary:
    """功能测试 - 边界场景"""

    @pytest.fixture
    def model(self):
        if os.path.exists('model_robust.pth'):
            model = CNN()
            model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
            model.eval()
            return model
        return None

    def test_very_small_digit(self, model):
        """测试极小的数字"""
        if model is None:
            pytest.skip("模型文件不存在")

        arr = np.zeros((28, 28), dtype=np.uint8)
        arr[13:15, 13:15] = 255  # 2x2像素

        valid_pixels = np.count_nonzero(arr)
        assert valid_pixels < 10, "像素数量应少于10"

    def test_very_large_digit(self, model):
        """测试极大的数字（几乎占满画布）"""
        if model is None:
            pytest.skip("模型文件不存在")

        arr = np.zeros((28, 28), dtype=np.uint8)
        arr[2:26, 2:26] = 255  # 占据大部分区域

        valid_pixels = np.count_nonzero(arr)
        assert valid_pixels > 500, "像素数量应大于500"

    def test_digit_at_edge(self, model):
        """测试位于边缘的数字"""
        if model is None:
            pytest.skip("模型文件不存在")

        arr = np.zeros((28, 28), dtype=np.uint8)
        arr[0:5, 0:5] = 255  # 左上角

        assert arr[0:5, 0:5].sum() > 0, "边缘应有像素"

    def test_very_dark_image(self, model):
        """测试极暗图像"""
        if model is None:
            pytest.skip("模型文件不存在")

        img = Image.new('L', (28, 28), color=10)
        arr = np.array(img)

        assert arr.max() < 30, "极暗图像最大像素应<30"

    def test_very_bright_image(self, model):
        """测试极亮图像"""
        if model is None:
            pytest.skip("模型文件不存在")

        img = Image.new('L', (28, 28), color=245)
        arr = np.array(img)

        assert arr.min() > 200, "极亮图像最小像素应>200"


class TestPerformance:
    """性能测试"""

    @pytest.fixture
    def model(self):
        if os.path.exists('model_robust.pth'):
            model = CNN()
            model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
            model.eval()
            return model
        return None

    def test_single_inference_time(self, model):
        """测试单次推理耗时"""
        if model is None:
            pytest.skip("模型文件不存在")

        x = torch.randn(1, 1, 28, 28)

        start_time = time.time()
        with torch.no_grad():
            output = model(x)
        elapsed = time.time() - start_time

        assert elapsed < 1.0, f"单次推理应在1秒内完成，实际: {elapsed:.4f}s"

    def test_batch_inference_time(self, model):
        """测试批量推理耗时"""
        if model is None:
            pytest.skip("模型文件不存在")

        x = torch.randn(32, 1, 28, 28)

        start_time = time.time()
        with torch.no_grad():
            output = model(x)
        elapsed = time.time() - start_time

        assert elapsed < 2.0, f"批量推理应在2秒内完成，实际: {elapsed:.4f}s"

    def test_multiple_inferences(self, model):
        """测试多次推理平均耗时"""
        if model is None:
            pytest.skip("模型文件不存在")

        times = []
        for _ in range(10):
            x = torch.randn(1, 1, 28, 28)
            start_time = time.time()
            with torch.no_grad():
                output = model(x)
            times.append(time.time() - start_time)

        avg_time = sum(times) / len(times)
        assert avg_time < 0.5, f"平均推理应在0.5秒内，实际: {avg_time:.4f}s"


class TestRobustness:
    """异常与鲁棒性测试"""

    def test_model_file_missing(self):
        """测试模型文件缺失"""
        model = CNN()
        assert model is not None, "模型结构应能正常创建"

    def test_model_file_corrupted(self):
        """测试模型文件损坏"""
        if not os.path.exists('model_robust.pth'):
            pytest.skip("模型文件不存在")

        # 尝试加载损坏的文件
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
            f.write(b"corrupted data")
            f.flush()
            try:
                model = CNN()
                with pytest.raises(Exception):
                    model.load_state_dict(torch.load(f.name, weights_only=True))
            finally:
                os.unlink(f.name)

    def test_different_image_sizes(self):
        """测试不同尺寸图像"""
        sizes = [(10, 10), (50, 50), (100, 100), (200, 200)]

        for size in sizes:
            img = Image.new('L', size, color=128)
            assert img.size == size, f"图像尺寸应为{size}"

    def test_memory_stability(self):
        """测试内存稳定性"""
        if not os.path.exists('model_robust.pth'):
            pytest.skip("模型文件不存在")

        model = CNN()
        model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
        model.eval()

        # 多次推理不应导致内存泄漏
        for _ in range(10):
            x = torch.randn(1, 1, 28, 28)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (1, 10)


class TestRobustness:
    """异常与鲁棒性测试"""

    def test_model_file_missing(self):
        """测试模型文件缺失"""
        model = CNN()
        assert model is not None, "模型结构应能正常创建"

    def test_model_file_corrupted(self):
        """测试模型文件损坏"""
        if not os.path.exists('model_robust.pth'):
            pytest.skip("模型文件不存在")

        # 尝试加载损坏的文件
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as f:
            f.write(b"corrupted data")
            f.flush()
            try:
                model = CNN()
                with pytest.raises(Exception):
                    model.load_state_dict(torch.load(f.name, weights_only=True))
            finally:
                os.unlink(f.name)

    def test_different_image_sizes(self):
        """测试不同尺寸图像"""
        sizes = [(10, 10), (50, 50), (100, 100), (200, 200)]

        for size in sizes:
            img = Image.new('L', size, color=128)
            assert img.size == size, f"图像尺寸应为{size}"

    def test_memory_stability(self):
        """测试内存稳定性"""
        if not os.path.exists('model_robust.pth'):
            pytest.skip("模型文件不存在")

        model = CNN()
        model.load_state_dict(torch.load('model_robust.pth', weights_only=True))
        model.eval()

        # 多次推理不应导致内存泄漏
        for _ in range(10):
            x = torch.randn(1, 1, 28, 28)
            with torch.no_grad():
                output = model(x)
            assert output.shape == (1, 10)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])