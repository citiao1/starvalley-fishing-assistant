# 星湾自动钓鱼助手

Windows 桌面钓鱼助手，支持上钩识别、自动收杆、自动喂食、实时监测和体力数字位置校准。使用 ONNX Runtime 进行推理，支持 DirectML / CPU。

当前正式版为 **v0.2**：加入高级收杆、鱼线范围锁定、后台实时监测和 HDR 画面转换。首次默认使用鱼线＋杆尾联合识别与三色策略。离线验证范围见发布记录；不同场景与电脑的识别效果仍需实测。

![助手首页](docs/界面预览/首页.jpg)

## 下载与安装

- [v0.2 正式版下载与更新说明](https://github.com/citiao1/starvalley-fishing-assistant/releases/tag/v0.2)
- [直接下载单文件离线安装包](https://github.com/citiao1/starvalley-fishing-assistant/releases/download/v0.2/Starbay-Fishing-Setup.exe)
- [历史正式版 v1.1.4](https://github.com/citiao1/starvalley-fishing-assistant/releases/tag/v1.1.4)

下载 `Starbay-Fishing-Setup.exe`，运行中文安装向导即可。安装包内含程序、模型、模板和运行库，无需自行安装 Python。桌面和开始菜单快捷方式默认勾选。普通安装离线完成；缺少系统媒体组件的 Windows N 版可能需要另外补装系统功能，见[离线安装包说明](docs/离线安装包.md)。

## 使用

1. 启动游戏，使 `PetitPlanet.exe` 窗口可见并保持前台。
2. 启动助手，先保持“预览 / 仅识别”开启，点击“开始检测”。
3. 在“实时监测”中检查上钩识别框和体力数字区域。位置不对时，点击“校准体力数字”，用最近预览或游戏截图框选完整数字。
4. 确认识别正确后，关闭“预览 / 仅识别”，按需打开总开关、自动收杆和自动喂食。
5. 按 **F12** 紧急停止自动输入。解除急停需要停止并重新启动检测会话。

首次启动总开关、自动收杆、自动喂食均关闭。程序只向当前前台的目标游戏窗口发送输入，不主动抢焦点。失去前台时可继续实时监测，但自动输入立即停止；最小化或采集过期会暂停处理。

## 本版变化

- 新版首页、实时监测、诊断日志和分组设置，支持窗口缩放与界面动效。
- 采集与推理设备显示可理解的硬件名称，区分显示输出设备和推理设备。
- 多显示器匹配、采集空帧处理、运行中参数更新和模型切换修复。
- 默认 DXcam 采集游戏客户区，游戏需保持可见且无遮挡；可在设置中选用 WGC 或 MSS。
- 体力数字区域按画面宽高比保存，分辨率变化时换算；HUD 布局或缩放变化后需重新校准。
- 自动收杆和喂食独立开关，收杆优先；喂食根据识别状态变化确认，连续输入失败会暂停。
- 单个 EXE 的离线安装器，支持快捷方式及旧版本设置继承。

模型置信度与收杆置信度默认均为 **0.30**。前者过滤检测框，后者决定是否允许收杆；已有保存的有效设置会保留。饱食度数字的默认识别区域已同步当前游戏 HUD；自定义校准仍优先。喂食默认确认为 3 帧、最小间隔 0.80 秒、重试间隔 0.75 秒、失败上限 3 次，实际连续发送间隔不会短于最小间隔。默认采集和推理目标为 10 FPS、模型尺寸 768、关闭实时预览。Auto 推理比较 DirectML 与 CPU 耗时，不能保证消除游戏掉帧。完整记录见[版本整合说明](docs/版本整合说明.md)和[v0.2 发布记录](docs/release-summary-v0.2.md)。

## 高级收杆与蓝框

默认“鱼线优先＋杆尾补充”，也可选“仅鱼线”；纯杆尾选项已移除。默认三色策略：白色、黄色长按，红色按可调间隔连点，无法确认时松开。可选“只检测红线”，其规则为未确认红色时默认长按。连点首次默认 100ms，范围 50–1000ms。

确认高级图标后，每轮先固定长按 **1.2 秒**，这段时间忽略颜色与鱼线漏检；失焦、急停、图标消失或采集过期仍松开。稳定识别鱼线 **500ms** 后，以蓝框固定本轮检测大范围，框外候选不参与鱼线识别；漏检和颜色变化不会拖动蓝框。高级图标连续消失 500ms 后，下一轮重新确定范围。原窄带鱼线遮罩及其开关已删除，蓝框继续保留。

## 从 v0.1 升级

退出旧助手，运行 v0.2 安装包并选择原安装根目录。安装器将程序及依赖放入 `v0.2`，从同目录的 `v0.1` 继承设置和校准，更新快捷方式；旧版目录留作回退。没有旧版则全新安装，重复安装 v0.2 会覆盖程序文件并保留设置。误选包含助手程序的 `v0.1` 子目录时，向导自动改回上一级根目录，避免嵌套安装。

升级保留原有有效参数，因此已保存的置信度、颜色策略可能不同于新默认值。旧“纯杆尾”设置自动转为联合模式，旧遮罩字段忽略并在保存时移除。

## 从源码运行

推荐 Windows 10/11 x64、Python 3.12 x64。PowerShell 中运行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements_onnx_directml.txt
.\.venv\Scripts\python.exe run_app_onnx.py
```

DirectML 运行库也包含 CPU provider。CUDA 路径为实验选项，应在独立环境使用 `requirements_onnx_gpu.txt`，不要同时安装多个 ONNX Runtime 发行包。旧的 PyTorch 入口和 `build_exe.ps1` 仅供历史开发使用，需要自行准备 torch / ultralytics 等依赖；当前发布统一使用 ONNX 入口。

## 测试与构建

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\build_exe_onnx.ps1 -Provider auto -PythonExe .\.venv\Scripts\python.exe -DistPath 发布版 -KeepBuild
$env:INNO_ISCC = 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
.\.venv\Scripts\python.exe release_tools/build_release.py v0.2
```

制作安装器需要 Inno Setup 6.7.3 或更高版本。输出为 `发布版/Release/v0.2/Starbay-Fishing-Setup.exe`；将安装器上传到 GitHub Release，不要提交到源码 Git 历史。PyInstaller 构建脚本会过滤 Poppler 路径并检查 ICU DLL。详见[安装包制作说明](docs/离线安装包.md)。

## 排障

- 日志位于运行目录 `app_data/logs/session.log`；启动失败看 `app_data/startup_error.log`。
- 找不到窗口：检查游戏进程名、窗口是否最小化，以及游戏与助手的权限级别。
- 能识别但不动作：检查预览模式、总开关、对应动作开关、前台窗口和 F12 急停状态。
- 画面选错屏：在设置中检查采集来源、显示器和采集设备。推理显卡不一定是驱动显示器的显卡。
- 体力数字识别错误：用与采集范围一致的截图重新校准；游戏 HUD 缩放和黑边会改变位置。
- 设置保存在 `app_data/settings.json`。安装器会保留或继承设置；需要恢复默认时，先关闭程序并备份该文件。
- 模型或 DLL 缺失：重新下载安装；分发便携目录时必须保留整个 `_internal` 目录。

不含收杆后自动抛竿、关闭结算界面及完整无人值守循环。离线测试不能代替实机游戏验证。

## 目录与素材

`fishing_assistant/` 为界面和检测逻辑；`models/`、`templates/` 为运行资源；`tests/` 为离线测试；`onnx_tools/` 为模型工具；`release_tools/` 为安装器源码。训练数据、录屏、个人设置、日志、构建缓存和宣传视频不进入源码仓库。

这是第三方工具，与游戏官方无关联。界面背景、图标及游戏画面的权利归原权利人；来源及说明见[界面与素材](docs/界面与素材.md)，来源标注不代表取得再分发授权。
