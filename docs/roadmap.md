# 后续研发路线

当前阶段：产品编辑闭环与效率（Phase 07）。本阶段优先降低用户修正成本，区分代码实现与真实环境验收。

| 优先级 | 事项 | 状态与验收标准 |
|---|---|---|
| 已有能力 | 多主体独立编辑及合成 | 本机已实际验证四段视频、双轨及三轨导出；身份质量另计。 |
| P0 | 断裂轨迹的用户手动合并、遮挡隐藏与短暂漏检插值 | Mac/OpenCV 14 项测试、真实篮球 Safari 修框导出及 API 隐藏双主体导出通过；真实双犬的同时可见轨迹被安全拒绝合并。无需重训。 |
| 已验收候审 | 按检查点区间拆分/重接 | 20 项自动化测试与实际浏览器操作通过；篮球回归、草地双犬与冲浪留出实际修复/完整成片。仅实际检查点边界，仍需人工确认。 |
| P1 | 自动身份重关联与轨迹稳定 | 用户确认的合并、遮挡隐藏和短暂补齐已有；自动寻找断裂编号并恢复身份尚未实现。实测修正次数及耗时，再决定自动化成本。 |
| 已实现候审 | 低分辨率代理分析 → 原片高清导出 | 3 组 A/B，代理非普遍提速且有损编码影响推荐，仍默认原片；实际代理分析后 4K/60fps 两主体高清成片完整。 |
| P0 | 性能归因与非降分辨率加速 | v41 实验加速复用同帧特征并调整 OpenCV 线程；两段同区间实测耗时减少 44%/26%，仍需对轨迹身份差异做验证。重点追踪器及额外检测。 |
| P2 | 音轨保留、编辑状态持久化及文字避让 | 尚未实施，依据真实剪辑用途逐项排期。 |
| 条件触发 | 推荐器续训、额外检测器或规则调整 | 同一回归集确认故障层，再用未见视频验证；以维持主要主体、减少修正、可接受耗时为晋级条件。 |

[阶段 07 真实视频测试](../research/phase_07_editing_workflow/evidence/2026-12-28_multi_subject_validation.md) · [代理方案](../research/phase_07_editing_workflow/evidence/2026-12-28_proxy_resolution_plan.md)

[轨迹断裂修复候审记录](../research/phase_07_editing_workflow/evidence/2026-12-28_track_repair.md) · [Mac 实机验收](../research/phase_07_editing_workflow/evidence/2026-12-28_track_repair_native_validation.md)

[2026-12-29 分段拆分与重接验证](../research/phase_07_editing_workflow/evidence/2026-12-29_segment_repair.md)

[2026-12-29 性能归因、实验加速与原片高清导出](../research/phase_07_editing_workflow/evidence/2026-12-29_performance_diagnosis.md)
