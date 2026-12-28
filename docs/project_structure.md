# 项目结构与维护指南

## 双层组织原则

运行代码按产品责任划分；历史实验按研究阶段划分。不要为每天的工作复制一份生产代码，也不要将所有历史算法放在根目录。阶段档案保留原版本号和来源，便于复盘及重现实验。

```text
server.py                         # 兼容启动入口
app/
  backend/server.py               # 上传、任务、会话、预览、导出
  frontend/                       # HTML / JS / CSS、案例配置
src/
  pipelines/baseline.py            # v17：正式本机默认
  pipelines/experimental.py        # v41：可选实验
  recommendation/                 # 视觉特征、排序、网络、在线决策
  tracking/keyframes.py           # 手动关键帧与修正
  tracking/repair.py              # 合并编号、遮挡隐藏与短暂漏检插值
  rendering/text_overlay.py       # 文字位置、样式、插值、合成
models/                            # v1 正式权重；v2/v3 候选权重
research/
  phase_01_detector_evaluation/
  phase_02_recommender_training/
  phase_03_tracking_validation/
  phase_04_local_mvp/
  phase_05_detector_fusion/
  phase_06_public_showcase/
  phase_07_editing_workflow/
docs/                              # 统一日志、边界、路径映射
tests/
release/                           # 本机包构建、跨系统启动脚本
website/                           # 静态公开站点源码
data/                              # 本机资料，不提交 Git
```

## 当前处理链

原始视频 → 解码与分析尺寸缩放 → 检测候选 → 推荐器评分 → 在线决策及身份关联 → 可选轨迹 → 用户选择文字、样式与修正 → 插值与原片渲染 → MP4。

检测器是外部预训练模型；推荐器使用冻结权重；在线规则是程序逻辑，不是另一份模型权重。当前检测、推荐、关联仍集成在两个 pipeline 中，**本次仅重排路径与导入，没有将算法强行拆成新的独立模块或重训**。

| 责任 | 文件 |
|---|---|
| 特征提取 | [visual_features.py](../src/recommendation/visual_features.py) |
| 特征排序 | [ranker.py](../src/recommendation/ranker.py) |
| 推荐器网络/训练定义 | [editorial_model.py](../src/recommendation/editorial_model.py) |
| 在线决策 | [online_decision.py](../src/recommendation/online_decision.py) |
| 默认流水线 | [baseline.py](../src/pipelines/baseline.py) |
| 实验流水线 | [experimental.py](../src/pipelines/experimental.py) |
| 轨迹校正 | [keyframes.py](../src/tracking/keyframes.py) |
| 断裂轨迹修复 | [repair.py](../src/tracking/repair.py)，后端验证修复计划，预览与导出共享修复坐标 |
| 渲染 | [text_overlay.py](../src/rendering/text_overlay.py) |

命令行检查：`python -m src.pipelines.baseline --help`；`python -m src.pipelines.experimental --help`。本机服务仍使用 `python server.py`。网站源码构建为静态文件；`cloudflare-site` 部署分支不参与本次重构，不会因 main 的目录整理而切换版本。

## 如何查历史文件

- [研发历程](development_history.md) 是主题入口；各阶段 README 采用一致模板。
- [迁移映射](relocation_map.csv) 将原 main 的文件对应至新位置，记录快照与哈希。
- [早期档案索引](archive_inventory.csv) 记录来源组、原相对路径及原始/归档 SHA-256。
- [历史档案使用说明](archive_reproduction.md) 解释原路径、依赖和如何复现。
- 不要直接运行归档目录中的脚本作为现行工具。新增实验放入对应阶段或新的阶段，而新增产品功能放入 app/src/tests；当阶段目标变化时增设阶段，而非每日增设根目录。
