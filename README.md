# 视频主体跟随 · 本机原型

这个仓库同时保存了**可运行的本机工具**与**开发过程中的实验快照**。如果只想快速看清文件分工，先读[项目结构导览](项目结构.md)。

| 想做什么 | 从哪里开始 | 当前状态 |
| --- | --- | --- |
| 先看操作和下载安装包 | [公开演示页](https://video-subject-tracker-local.ariana0926-liu.chatgpt.site/) | 页面是预设轨迹的交互示意；ZIP 运行基础版 v17 |
| 在仓库中运行工具 | `python server.py`，详见下文“运行” | 默认 v17；v41 需本机额外权重并主动选择 |
| 理解识别、推荐、追踪和文字导出 | [项目结构导览](项目结构.md) | 区分在线规则与训练权重 |
| 查看人工审核和实验结论 | [`training_rounds/`](training_rounds/) | 已审核素材的开发回归，不是新视频准确率 |

仓库顶层的 `day6_`、`day8_`、`day9_` 文件是**当前推理还会导入的模块**；`recommend_video_v18.py` 到 `recommend_video_v40_*.py` 是保留原名的实验快照。文件名中的天数和版本号记录开发过程，不表示有 41 个已上线模型。有关保留原文件名的原因和各阶段用途，见[项目结构导览](项目结构.md)。

上传 MP4 或 MOV，查看检测候选与推荐轨迹，选中主体后输入文字。文字可以沿虚线圆环拖动到任意方向，播放时实时预览，并导出跟随视频。界面使用深蓝 `#053d61`、青绿 `#5ce0d8`（可选推荐）和金黄 `#f0c645`（当前选择）。

## 第一版目标与当前状态

**目标：让用户用尽量少的操作，为短视频中的一个可辨认主体添加跟随文字。** 系统提出若干可选主体（可以一个都不选）；用户选择主体、输入文字、实时调整文字方向，并导出视频。如果漏框或跟错对象，用户应能在关键帧点选或画框修正，然后继续跟随、预览和导出。模型负责减少操作，不要求在所有新视频上自主判断完全正确。

目前本机界面已支持上传、从已有推荐轨迹中选择、文字方向预览和导出；**关键帧补框、纠正身份及修正后继续跟随尚未实现**。网页的分析版本开关默认 v17，可主动选择实验版 v41；v41 仅通过已审核素材的开发回归，没有新视频泛化结论，也未取代默认版。第一版不承诺任意物体都能自动找到、密集遮挡下每个个体都能分开、逐帧身份绝不跳转，或即时完成较长视频的分析。

接下来的优先级是：先用已审核素材区分“缺候选 / 候选选错 / 跨帧跟错 / 界面误报”，再设计关键帧修正闭环；只有当同一批难例上的可用主体数、修正次数和处理时间有净收益时，才引入额外模型或继续训练推荐器。实施事项见 [Issue #1](https://github.com/926eridanusliu/video-subject-tracker/issues/1)。范围与成本复盘见 [`training_rounds/2026-12-23/project_cost_scope_review.md`](training_rounds/2026-12-23/project_cost_scope_review.md)；十个已审核关键画面的故障归因见 [`training_rounds/2026-12-23/fault_attribution_review.md`](training_rounds/2026-12-23/fault_attribution_review.md)，人工边界与代码规则的一致性筛查见 [`training_rounds/2026-12-23/rule_consistency_audit.md`](training_rounds/2026-12-23/rule_consistency_audit.md)。

## 运行

需要 Python 3.11+。在仓库目录执行：

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

打开 <http://127.0.0.1:8765>。首次分析时，TorchVision 可能需要下载预训练 Faster R-CNN 检测权重；仓库内的 `model/editorial_v1.pt` 是本项目训练得到的推荐模型，推理时会校验 SHA-256。服务只监听本机，关闭终端进程即可停止。

教授展示用的公开页面是 <https://video-subject-tracker-local.ariana0926-liu.chatgpt.site/>。页面提供预设轨迹的操作示意和 Mac/Windows 本机体验包；它不接收视频，也不在 Cloudflare 上运行 PyTorch。`release/build_release.py` 从运行所需文件生成 v17 ZIP 并校验推荐权重，`website/build_site.py` 复制该 ZIP、写入 SHA-256 并生成静态展示页。公开包不含作者视频、训练数据或 v41 的大型外部模型。首次运行需安装 Python 依赖并下载 TorchVision 检测权重；Windows 启动脚本尚未在 Windows 设备上实测。

选择小于 300 MB 的 MP4 或 MOV，点击“分析视频”。推荐框会按每秒一个检查点出现；点击框或右侧轨迹，输入 1–40 个字的单行文字，在画面上拖动文字或虚线环调整 360° 方向，也可以用滑杆微调。虚线环只用于编辑，不会写入导出视频。当前只导出一条选中轨迹，最长边为 1080 像素，**不保留音轨**。

演示卡片进入单独案例页。若该案例有可选主体，页面会预选首条轨迹；在视频上方输入文字即可直接看跟随预览，播放或拖动进度条能检查后续画面。右侧编辑框与预览输入同步。无推荐主体的案例只展示系统不推荐的结果，不提供跟随文字输入。

“实验版 v41”只对本次上传生效，会比基础版更慢；两种版本的分析记录分别保存，恢复会话时显示实际使用的版本。实验版另需本机的官方 Mask R-CNN v2 与 YuNet 2023mar 权重。默认查找 `~/Downloads/maskrcnn_resnet50_fpn_v2_coco-73cbd019.pth` 和 `~/Downloads/face_detection_yunet_2023mar.onnx`；路径不同可在启动服务前设置 `VIDEO_V41_MASK_MODEL` 和 `VIDEO_V41_FACE_MODEL`。缺文件时实验选项不可选，基础版仍可用。脚本会校验权重哈希；实验版所需权重和上传视频均不存入仓库。

## 文件与数据

- `server.py`：本机 HTTP 服务、上传、分析与导出任务。
- `recommend_video_v17.py`：检测、推荐与追踪；`day6_visual_features.py`、`day8_pretrained_ranker.py`、`day9_editorial_train.py`、`day9_editorial_online.py` 提供推理所需的特征、网络结构和函数。
- `model/editorial_v1.pt`：冻结的推荐权重；`render.py` 负责文字位置插值与导出。
- `static/`：操作界面；`data/`：本机上传、检查点、预览与导出，已被 Git 忽略。

本机原型有五段已审核素材的案例页（月亮、猫、柚子、纸杯蛋糕、碎杯），配置在 `demos.json`。**仓库不包含这些视频和运行数据**；新克隆的仓库首页会隐藏空案例列表，上传自己的视频即可使用。案例分类与已知问题见 `DEMO_CATALOG.md`，不能把这些训练素材当作新视频准确率评估。

## 实验候选

`train_editorial_v2.py`、`train_editorial_v3.py` 及对应小型候选权重记录已审核视频上的推荐器续训；`train_editorial_v4.py` 是未晋级的拟合实验。`recommend_video_v18.py` 至 `recommend_video_v41_postblind_candidate.py` 记录候选框、实例分割、人脸补框和跨帧身份关联的迭代。v34 曾在已审核竖屏录屏中补出真人脸部，但四段新视频的首次留出检查发现多鹿合框、竖屏界面误推荐及多轨运行较慢，因此未晋级。**默认界面仍运行 v17/v1，v41 只是主动选择的实验版。** 训练与回归记录见 `training_rounds/2026-12-20/README.md`、`training_rounds/2026-12-21/README.md` 和 `training_rounds/2026-12-23/v41_development_regression.md`。

## 当前边界

播放预览会在相邻可见检查点之间插值框与文字位置；隐藏主体时暂不显示文字，复现后沿原轨迹继续。MOV 额外解码为最多约 12 帧/秒的静音 JPEG 序列供浏览器预览。推荐结果仍可能漏掉主体或关联错对象；旧海鸟素材末帧曾出现追踪不稳定。这个原型未做逐帧人工审核，也未实现音频保留。

检测器是外部 COCO 预训练模型，项目的视频标签主要训练后续的推荐判断，并没有将它们重新训练成通用物体识别器。实验版另需本机提供 TorchVision Mask R-CNN v2 和 OpenCV Zoo YuNet 2023mar 权重；这两个大模型/外部模型文件和视频本体均未放入仓库。竖屏 UI、遮挡、密集重叠及场景切换可能导致误报、漏报或身份跳转，最新留出视频已证实其中的界面误推荐和多鹿合框。最多显示五个同时推荐的主体，是界面上限，不代表超过五个主体的画面必须整段拒绝。训练拟合与已审核视频回归不是新视频准确率；已打开的四段视频从此只能作为开发回归素材。
