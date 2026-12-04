# ONNX 模型工具

当前推荐入口是 `run_app_onnx.py`，默认 Auto 比较 DirectML / CPU。模型导出和性能对比属于开发工具，不是安装器运行依赖。

## 导出与静态模型

在独立开发环境安装 `onnx`、`onnxslim`；从 PyTorch 权重导出还需要 `torch` 和 `ultralytics`。

```powershell
python onnx_tools/export_model.py --weights runs/fishing_yolo11n_v1/weights/best.pt --output-dir build/onnx-export
python onnx_tools/export_model.py --onnx models/best.onnx --static 448 768 --output-dir build/onnx-export
```

动态模型不内置 NMS。静态模型必须使用明确的高、宽，二者均为 32 的正整数倍。仓库保留动态 `models/best.onnx` 和静态 `models/best_448x768.onnx`。

## 对比与验证

`benchmark_backends.py --help` 查看 PyTorch / ONNX 对比参数；CUDA 与 DirectML 运行库应分开安装。

```powershell
python onnx_tools/benchmark_backends.py --weights runs/fishing_yolo11n_v1/weights/best.pt --onnx models/best.onnx --images dataset_final/images/val
python onnx_tools/validate_models.py --output build/model-validation.json
```

完整验证脚本需要本地 `dataset_final/images/val`、`dataset_final/labels/val` 和可用的 DirectML 设备。数据集不随源码分发。脚本指定的 DirectML 设备为 1；其他机器使用前需按实际设备调整。

## 无游戏离线诊断

```powershell
python run_app_onnx.py --diagnose --mode inference_only --image path/to/game-screenshot.png --provider cpu --seconds 5 --output build/inference.json
```

此命令只使用给定图片，不采集游戏也不发送输入。游戏 FPS 应另行实测，不能用推理耗时代替。