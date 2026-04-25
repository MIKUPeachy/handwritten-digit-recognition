# 手写数字识别软件测试报告

## 测试执行结果

**测试时间：** 2026-04-24
**测试工具：** pytest
**Python版本：** 3.10.13
**测试文件：** tests/test_core.py

### 原始测试输出

```
============================= test session starts ==============================
platform darwin -- Python 3.10.13, pytest-9.0.3, pluggy-1.6.0
cachedir: .pytest_cache
rootdir: /Users/peachy/CodingProject/SoftwareTestingProject
collecting ... collected 28 items

tests/test_core.py::TestCNNModel::test_model_forward PASSED              [  3%]
tests/test_core.py::TestCNNModel::test_model_output_range PASSED         [  7%]
tests/test_core.py::TestCNNModel::test_model_batch_processing PASSED     [ 10%]
tests/test_core.py::TestCNNModel::test_prediction_result_valid PASSED    [ 14%]
tests/test_core.py::TestCenterOfMass::test_center_of_mass_normal PASSED  [ 17%]
tests/test_core.py::TestCenterOfMass::test_center_of_mass_empty PASSED   [ 21%]
tests/test_core.py::TestCenterOfMass::test_center_of_mass_corner PASSED  [ 25%]
tests/test_core.py::TestImageProcessing::test_image_resize PASSED        [ 28%]
tests/test_core.py::TestImageProcessing::test_normalization PASSED       [ 32%]
tests/test_core.py::TestImageProcessing::test_tensor_conversion PASSED  [ 35%]
tests/test_core.py::TestFunctionalNormal::test_normal_digit_image PASSED [ 39%]
tests/test_core.py::TestFunctionalNormal::test_various_digits PASSED     [ 42%]
tests/test_core.py::TestFunctionalAbnormal::test_empty_canvas PASSED     [ 46%]
tests/test_core.py::TestFunctionalAbnormal::test_blur_image PASSED       [ 50%]
tests/test_core.py::TestFunctionalAbnormal::test_wrong_path PASSED       [ 53%]
tests/test_core.py::TestFunctionalAbnormal::test_corrupted_image PASSED [ 57%]
tests/test_core.py::TestFunctionalBoundary::test_very_small_digit PASSED [ 60%]
tests/test_core.py::TestFunctionalBoundary::test_very_large_digit PASSED [ 64%]
tests/test_core.py::TestFunctionalBoundary::test_digit_at_edge PASSED    [ 67%]
tests/test_core.py::TestFunctionalBoundary::test_very_dark_image PASSED [ 71%]
tests/test_core.py::TestFunctionalBoundary::test_very_bright_image PASSED [ 75%]
tests/test_core.py::TestPerformance::test_single_inference_time PASSED   [ 78%]
tests/test_core.py::TestPerformance::test_batch_inference_time PASSED    [ 82%]
tests/test_core.py::TestPerformance::test_multiple_inferences PASSED     [ 85%]
tests/test_core.py::TestRobustness::test_model_file_missing PASSED       [ 89%]
tests/test_core.py::TestRobustness::test_model_file_corrupted PASSED     [ 92%]
tests/test_core.py::TestRobustness::test_different_image_sizes PASSED   [ 96%]
tests/test_core.py::TestRobustness::test_memory_stability PASSED         [100%]

============================== 28 passed in 1.53s ==============================
```

### 测试结果汇总

| 状态 | 数量 |
|------|------|
| PASSED | 28 |
| FAILED | 0 |
| ERROR | 0 |
| SKIPPED | 0 |
| **总计** | **28** |

### 测试用例详情

#### TestCNNModel (4个测试)
- `test_model_forward` - 测试模型前向传播
- `test_model_output_range` - 测试模型输出范围
- `test_model_batch_processing` - 测试批量处理能力
- `test_prediction_result_valid` - 测试预测结果有效性

#### TestCenterOfMass (3个测试)
- `test_center_of_mass_normal` - 测试正常图像质心计算
- `test_center_of_mass_empty` - 测试空图像质心计算
- `test_center_of_mass_corner` - 测试角落区域的质心计算

#### TestImageProcessing (3个测试)
- `test_image_resize` - 测试图像resize
- `test_normalization` - 测试图像归一化
- `test_tensor_conversion` - 测试numpy到tensor转换

#### TestFunctionalNormal (2个测试)
- `test_normal_digit_image` - 测试正常数字图像识别
- `test_various_digits` - 测试多个数字的识别

#### TestFunctionalAbnormal (4个测试)
- `test_empty_canvas` - 测试空白画布
- `test_blur_image` - 测试模糊图像
- `test_wrong_path` - 测试错误路径
- `test_corrupted_image` - 测试损坏的图像文件

#### TestFunctionalBoundary (5个测试)
- `test_very_small_digit` - 测试极小的数字
- `test_very_large_digit` - 测试极大的数字
- `test_digit_at_edge` - 测试位于边缘的数字
- `test_very_dark_image` - 测试极暗图像
- `test_very_bright_image` - 测试极亮图像

#### TestPerformance (3个测试)
- `test_single_inference_time` - 测试单次推理耗时
- `test_batch_inference_time` - 测试批量推理耗时
- `test_multiple_inferences` - 测试多次推理平均耗时

#### TestRobustness (4个测试)
- `test_model_file_missing` - 测试模型文件缺失
- `test_model_file_corrupted` - 测试模型文件损坏
- `test_different_image_sizes` - 测试不同尺寸图像
- `test_memory_stability` - 测试内存稳定性

---

**测试结论：** 28个测试用例全部通过，通过率100%