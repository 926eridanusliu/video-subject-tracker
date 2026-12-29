# 视频主体跟随 · Video Subject Tracker

面向视频剪辑的本机 AI 原型：自动识别画面中值得跟随的主体，推荐可选轨迹，让用户添加文字、调整样式及位置，并导出合成视频。

**[在线体验与下载](https://video.ariana0926.com/)** · [技术架构](docs/project_structure.md) · [研发历程](docs/development_history.md) · [技术边界](docs/technical_boundaries.md) · [后续路线](docs/roadmap.md)

## 项目现状

- 基础版 **v17 + 推荐器 v1** 是本机默认；v41 是可主动选择的实验版，不是已全面验收的升级。
- 支持 MP4/MOV 上传、主体推荐、实时文字跟随预览、360° 位置拖动、字号及颜色、透明背景、逐主体关键帧修正。
- 本机开发版支持多主体独立设置和同时导出；四段真实视频完成实际导出验证，但不表示每个检测框和轨迹都准确。
- 本机候审版支持整轨合并、按实际检查点拆分/重接、遮挡隐藏及短暂插值；Mac/OpenCV 20 项自动化测试、真实浏览器操作及篮球、草地双犬、冲浪成片验证通过。不自动重新识别主体，不表示模型身份错误已全解决。
- 本机新增原片高清导出、代理分辨率实验与 v41 非降分辨率实验加速；导入高分辨率素材时提供可选的一键建议，原片/标准分析仍为默认。见[性能归因与验证](research/phase_07_editing_workflow/evidence/2026-12-29_performance_diagnosis.md)。
- 公开网站采用预计算案例，不在服务器上运行 PyTorch；下载包本机运行。线上部署分支与本仓库研发主分支独立。

## 快速运行

需要 Python 3.11+。Mac/Linux：

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python server.py
```

打开 <http://127.0.0.1:8765>。Windows 可使用 `release/start-windows.bat` 或按 [安装说明](release/README_FOR_VISITORS.md) 操作（Windows 实机尚未验证）。首次使用可能下载 TorchVision 官方检测权重。上传 MP4/MOV（小于 300 MB），选择一个或多个主体，为各自填写文字并调整样式，预览或暂停后修正关键帧；在“修复断裂轨迹”中合并同一物体的编号、拆分/重接其部分检查点、明确选择隐藏或补齐空白，最后导出 MP4。导出可选标准（最长边 1080 px）或原片分辨率，最多 20 条文字轨迹，暂不保留音轨。未填写文字的轨迹不参与合成。

v41 额外需要官方 Mask R-CNN v2、OpenCV Zoo YuNet 2023mar 权重；默认从 Downloads 查找，也可设置 `VIDEO_V41_MASK_MODEL`、`VIDEO_V41_FACE_MODEL`。缺失时仍可使用基础版。详见 [技术边界](docs/technical_boundaries.md)。

本仓库不包含原始训练视频或本机上传数据。五个本机案例需已有预计算数据；线上可直接体验。历史素材和案例含义见 [演示案例目录](docs/demo_catalog.md)。

## 目录导航

| 目录 | 用途 |
|---|---|
| `app/backend/`、`app/frontend/` | 本机 HTTP 服务和编辑器 |
| `src/pipelines/` | 默认 v17 与可选 v41 检测、推荐、跟踪流水线 |
| `src/recommendation/` | 特征、排序、推荐器及在线决策 |
| `src/tracking/`、`src/rendering/` | 关键帧校正、断裂轨迹修复与文字渲染 |
| `models/` | 冻结推荐权重和候选小型推荐权重 |
| `research/` | 按研发阶段保存的原始实验与审核证据 |
| `docs/` | 统一研发日志、架构、边界、路径索引 |
| `tests/` | 自动化回归测试 |
| `release/`、`website/` | 本机安装包构建与公开页面源码 |

## 研发历程

| 阶段 | 工作重点 |
|---|---|
| [01 检测器初筛](research/phase_01_detector_evaluation/README.md) | Day 1–4：预训练检测器、候选框评估 |
| [02 推荐器研究](research/phase_02_recommender_training/README.md) | Day 5–9：人工审核、局部与全局特征、教师—学生训练 |
| [03 跟踪与验证](research/phase_03_tracking_validation/README.md) | Day 10–12：在线身份、盲测与 v17 基线 |
| [04 本机 MVP](research/phase_04_local_mvp/README.md) | Day 13：上传、交互预览、文字跟随与导出 |
| [05 多检测器融合](research/phase_05_detector_fusion/README.md) | 2026-12-20–23：v18–v41、故障归因与成本复盘 |
| [06 公开展示](research/phase_06_public_showcase/README.md) | 2026-12-25–27：推广视频、网站、下载包 |
| [07 产品编辑闭环](research/phase_07_editing_workflow/README.md) | 2026-12-27–29：关键帧、多主体、分段轨迹修复及后续性能方案 |

阶段是工作主题而非互斥时间区间；同一时期可能有并行工作。历史日编号、原脚本名及 Git 历史仍保留。研究档案不是现行运行入口。

## 验证和下一步

```sh
python -m unittest discover -s tests
python release/build_release.py
```

当前优先级是**减少用户手动修正次数，而不是让模型永远正确**。已实现可控的轨迹断裂回接，已进行 [Mac 实机验收](research/phase_07_editing_workflow/evidence/2026-12-28_track_repair_native_validation.md)，并完成 [按区间拆分/重接的真实验证](research/phase_07_editing_workflow/evidence/2026-12-29_segment_repair.md)，已完成[性能归因、实验加速与原片高清导出](research/phase_07_editing_workflow/evidence/2026-12-29_performance_diagnosis.md)，后续验证加速对身份连续性和实际修正次数的影响；只有故障归因证明模型改进有净收益时才增加训练成本。见 [研发路线](docs/roadmap.md) 和 [Issue #1](https://github.com/926eridanusliu/video-subject-tracker/issues/1)。
