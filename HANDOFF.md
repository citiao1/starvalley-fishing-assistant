# 星布谷地自动钓鱼助手 — 跨设备交接文档（HANDOFF）

> 更新时间：2026-12-05  
> 当前分支：`main`（已与 GitHub `origin/main` 同步，未发布 Release/Tag）

---

## 1. 当前进度总览

1. **海岸线视觉自动跑图（已可用）**：
   - 已实现基于 **深度海水色域分割 + 扫描线海岸线拟合 + 前瞻 Pure-Pursuit 转向 + 陆地稀疏 LK 光流卡死检测** 的全自动沿海岸线巡航（`fishing_assistant/patrol.py`）。
2. **地标专项识别模型（已训练并接入跑图）**：
   - 已训练 YOLO11n 二分类地标模型 `models/patrol_landmarks.onnx`（`imgsz=512`，`0: pier` 木码头 / `1: cliff_rock` 尽头巨岩，DirectML 单帧约 `9.3 ms`）。
   - 已在 `patrol.py` 与 `engine.py` 中接入 `cliff_uturn`（遇尽头岩石 180° 掉头切换海侧）、`pier_bypass`（中距绕过码头）与 `pier_escape`（近距斜坡后退脱困）。
3. **鱼影识别模型（已训练导出，待接入主循环）**：
   - 已训练昼夜混合 YOLO11n 鱼影检测模型 `models/fish_best.onnx`（`imgsz=768`，`0: fish`，DirectML 单帧约 `21.8 ms`，验证集 `Precision=0.759 / Recall=0.611 / mAP50=0.622`），尚未接入 `engine.py` 触发自动停步抛竿。
4. **打包与单元测试**：
   - `build_exe_onnx.ps1` 已支持自动打包 `models/patrol_landmarks.onnx` 与 ICU 校验。
   - 全量单元测试（`unittest discover -s tests -v`）共 **181 项全部通过**。

---

## 2. 本次核心改动文件清单

| 文件路径 | 职责与主要改动 |
| :--- | :--- |
| `fishing_assistant/patrol.py` | 海岸线水陆分割、前瞻 Pure-Pursuit 巡航、LK 陆地光流防卡死、方向死锁与 `realign_side`、`search_shore` 抬头寻岸、`cliff_uturn` / `pier_bypass` / `pier_escape` 状态机、`PatrolRuntime` |
| `fishing_assistant/input_control.py` | 新增 `VK_SHIFT` 与 `tap_key()`（切换疾跑）、`move_mouse_relative()` 大角度自动分段平滑发送 `SendInput(MOUSEEVENTF_MOVE)`、移动按键 `set_held_keys()` / `release_movement_inputs()` |
| `fishing_assistant/onnx_detector.py` | 新增 `OnnxBiteDetector.detect_multiclass()` 支持多类别 YOLO ONNX 推理与按类别 NMS（原 `detect()` 保持不变） |
| `fishing_assistant/engine.py` | 加载 `patrol_landmarks.onnx` 并在预览画面绘制 `pier`（橙框）与 `cliff_rock`（红框）及巡航状态叠加 |
| `fishing_assistant/config.py` | 新增 `AppPaths.patrol_landmark_model_path`，默认开启 `patrol_sprint_enabled = True` |
| `fishing_assistant/ui.py` | 自动跑图开关及疾跑开关文案更新为「跑图时自动疾跑 (Shift)」 |
| `build_exe_onnx.ps1` | 若存在 `models\patrol_landmarks.onnx` 自动随 PyInstaller 一并打包 |
| `tests/test_patrol.py` | 覆盖海岸线视觉、Pure-Pursuit、LK 光流、地标绕行/掉头、方向死锁、抬头寻岸、`detect_multiclass` 与 UI/配置测试 |
| `models/patrol_landmarks.onnx` | 地标检测 ONNX 模型（`pier` / `cliff_rock`，10.0 MB） |
| `models/fish_best.onnx` | 昼夜鱼影检测 ONNX 模型（`fish`，10.0 MB） |
| `.gitignore` | 忽略本地训练环境 `.venv_train/`、临时打包目录 `dist_v*/`、数据集与录屏大文件 |

---

## 3. 已验证的关键游戏机制（避免新设备踩坑）

1. **视角旋转**：游戏内**直接移动鼠标即可转视角**（无需按住右键）；在 2560×1440 分辨率下，约 `35–40 px` 的 `SendInput(MOUSEEVENTF_MOVE)` ≈ `1°` 偏航，单帧大角度必须拆分成多段小增量发送（已在 `input_control.py::move_mouse_relative` 实现）。
2. **疾跑机制**：游戏里疾跑是**点按 `Shift`（或右键）切换**，而非长按。`PatrolRuntime` 在连续直行 `W` 满 `0.25s` 且处于对齐状态时点按一次 `VK_SHIFT`。
3. **海侧方向锁定**：进入巡航锁定最初海侧后保持定死；若绕路导致海面暂时落到画面反侧，通过 `realign_side` 原方向旋回，**只有识别到尽头岩石 `cliff_rock`（或连续二次卡死 `u_turn`）才会 180° 掉头切换海侧**。
4. **丢海抬头寻岸**：`search_shore` 找不到海面时会先抬高视角（`pitch_dy = -40`）看远方海平线，再交替前移与扫视；找回海面后温和回落视角（`pitch_dy = +25`）。
5. **Windows 中文路径禁忌**：若工程路径含中文（如 `D:\星布谷地`），OpenCV 严禁使用 `cv2.imread()`，必须使用 `cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)`。

---

## 4. 已知待解决的 2 个跑图问题（下一台设备优先处理）

> 本次按要求暂未改代码，以下为实测暴露的两个现象及参考截图（已保存至 `docs/handoff_images/`）：

### 问题 1：走上木码头后被平台空气墙拦住，只能从桥/斜坡口下桥
![走上码头平台被空气墙拦住](docs/handoff_images/issue1_pier_deck_invisible_wall.jpg)

- **现象**：角色偶尔在触发绕行前或斜向移动时沿木坡道走上了码头平台（`伊甸之星`）。码头平台靠近沙滩与海面的边缘存在**空气墙**，按 `W+D` 无法直接跳下，只能顺着来时的木斜坡原路退下。
- **建议修复方案**：
  1. 在 `patrol.py` 中进一步**提前触发 `pier_bypass`**（放宽远景宽度/下边缘阈值或增大横向避让提前量），尽量避免走上斜坡；
  2. 新增**「身处码头平台」检测与专用下桥脱困**：当检测到脚下为木地板色域 + `pier` 检测框覆盖画面中下部（如 `y2 >= 0.78`）且出现低位移受阻时，不再按 `W+D` 顶空气墙，改为执行「后退/转向寻找斜坡入口下桥」的脱困序列。

### 问题 2：海边红褐色大块礁石偶发误识别为 `pier`（码头）
![红褐色礁石偶发误识别为码头](docs/handoff_images/issue2_reef_rock_false_pier.jpg)

- **现象**：海边暖红褐色大型珊瑚礁石在部分角度下纹理/颜色与木码头接近，偶发被 `patrol_landmarks.onnx` 误检为 `pier`，导致无故向内侧绕行。
- **建议修复方案**：
  - 从录屏或实机截图中采集该礁石昼夜多角度画面，作为**难负样本（hard negatives，空标签）**加入地标训练集（或新增第 3 类 `reef_rock` 显式区分），重新微调并覆盖导出 `models/patrol_landmarks.onnx`。

---

## 5. 下一阶段主线任务：接入鱼影模型，打通全自动钓鱼闭环

`models/fish_best.onnx` 已提交到仓库，建议在新设备上按以下流程接入 `fishing_assistant/engine.py`：
1. 在 `DetectionWorker` 中加载 `models/fish_best.onnx`（输入 `768`，建议运行时置信度阈值 `>= 0.45` 以过滤夜间水草弱误检）。
2. 巡航状态下以约 `5 Hz` 检测鱼影；连续 `2–3` 帧稳定检出 `fish` 时暂停巡航（`yield_reason="发现鱼影"`）。
3. 根据鱼影框中心相对海面的位置微调视角面向海面并点击左键抛竿，随后进入现有闭环：**等待 `best.onnx` 上钩图标 → 自动普通/高级收杆 → 体力归零自动按 `Z` 喂食 → 起鱼恢复待机（`Tab` 图标重现）→ 恢复沿海岸巡航**。

---

## 6. 新设备接手与常用命令

### 环境准备
```powershell
git pull origin main
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
> 本地运行与打包所需权重（`models/best.onnx`、`models/best_448x768.onnx`、`models/fish_best.onnx`、`models/patrol_landmarks.onnx`）均已随 Git 同步，无需额外下载。  
> 原始录屏 `.mp4`、训练数据集 `dataset_fish/` 与 `dataset_landmarks/`、`runs/`、`.venv_train/` 与旧版打包目录 `dist_v*/` 已由 `.gitignore` 排除，保留在原设备 `D:\星布谷地`。

### 运行全量单元测试
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### 打包 ONNX 版 EXE（Windows）
```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.\build_exe_onnx.ps1 -Provider auto -PythonExe .\.venv\Scripts\python.exe -DistPath dist_next
```
