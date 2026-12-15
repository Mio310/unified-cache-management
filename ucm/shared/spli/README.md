# SPLI 缓存管理性能优化与差异化扩展

## 优化概述

在保留评分公式、历史样本、淘汰顺序和物理缓存安全约束的前提下，减少前台缓存管理的重复排序、路径扫描和评分输入采集，并降低评分发布和对象释放的锁内开销。改动集中于 `shared/spli/`，不改变 Connector 和 Native Store 接口。

本文档前六节描述main已有的性能栈；其后描述合并分支相对main新增的差异化优化。相同或相似的排名、私有尾部、WRD增量统计、评分事件和锁外回收实现均保留main版本，不重复叠加zhouwei分支实现。

## Session 排序

`EvictionSelector::PrepareRank` 在 `eviction.cc` 中构造包含 SessionKey、Session 节点、当前分数和最近访问值的 `RankEntry`。比较器 `Less` 按分数、最近访问值、SessionKey 升序比较，避免每次比较重复查询表或复制身份。成员变化时重建；否则更新每个实时排序键，再检查相邻项是否仍有序，只有准确有序时复用排序位置。

## 淘汰候选检索

`RequestRuntime::Session::residentPath` 和 `SetIndexedPosition` 维护驻留路径与私有尾部；`OnResidencyResult`、请求结束及 Close 等状态变化更新索引。`EvictionSelector::RebuildPrivateRanks`、`PrivateChanged` 和 `FindPrivate` 以排名位图跳过没有结构性私有尾部候选的 Session；索引不一致或不可用时回退扫描。共享块继续检查所有 owner 和后缀驻留情况。结构性候选不等于可物理淘汰：`Eligible`、`Reclaimable` 及底层物理资格检查仍处理保护、引用、Ready、generation 和实际删除回执。

## 历史复用距离统计

`WrdStatistics` 保留原有样本与时间线；`ScoreBuilder::UpdateHistory`、`Append` 和 `Distribution` 按历史追加增量维护全局和各 Session 分桶计数，归一化继续用于评分。复制写入尾部时验证旧前缀；无法证明历史连续时精确重建。`Remap` 在 Ghost 分桶边界改变时用保留样本重新分桶，不改变桶边界、概率或 WRD 定义；目标跨越多个历史版本时依次处理完整后缀，并拒绝未来样本。这减少历史统计处理，不应将局部 CPU 收益直接当作端到端加速。

## 异步评分

原前台评分输入需要遍历活跃 Session。`RequestRuntime::RecordScoreEvent` 在状态变化时记录 Begin、Commit、Close、Abort；`CaptureIncrementalScores` 提交带事件 frontier、历史快照、Ghost 和 revision 的 `ScoreTarget`。`ScoreEvents` 独立保存事件页，因此待处理评分目标被合并时必要事件仍保留。`ScoreBuilder::InputMirror::CatchUp` 只处理目标 frontier 内事件，以镜像维护活跃生命周期、最近访问、全局 Observed-WRD 和各 Session 的 Last-WRD、Q90；所有活跃 Session 的评分仍由后台生成，不是只更新当前 Session。目标一致性、回退及未来版本检查不通过时拒绝构建。

## 评分发布与消费

`ScoreBuilder::Build` 发布完整评分表及按 ordinal 索引的紧凑 `ScoreView`；`LatestWorker::ReadPart` 向前台提供视图。`PrepareRank` 的复用检查使用最新评分与访问值重建键，仅在成员未变且当前顺序仍按完整比较器有序时保留排名；分数更新仍被消费，共享块的 `SharedNoisyOr` 使用当前视图。排名及私有索引版本有效时复用位图。`LatestWorker` 对完整旧评分对象执行锁外回收，并在回收完成后才报告空闲。

## 差异化淘汰同分策略

main的主排序仍是分数、最近访问值和SessionKey。合并分支在分数完全相等时继续比较 `max(0, q90 - Observed)`，优先淘汰 q90 超出当前观测复用距离更多的Session；若仍相等，再比较 `max(Observed, LastWRD, q90)`，优先淘汰下界更大的Session。两项分别由 `UCM_SPLI_TIE_Q90_OBV` 和 `UCM_SPLI_TIE_LOWER_BOUND` 控制，默认开启。并列比较仍以最近访问值和SessionKey收尾，因此顺序确定。物理保护、引用、Ready、generation 和删除回执检查不变。

`ScoreView` 新增并行的 q90-excess 和下界数组，与分数使用同一 ordinal；`PrepareRank` 的成员、访问和评分revision复用逻辑继续有效。没有评分行的bootstrap候选，两项扩展键均为0。

## 请求内评分可见性

一次受容量压力的请求首次选择victim时，冻结当时发布的 `ScoreView`，该请求后续压力调用复用同一视图；End 成功后清除冻结。这样后台评分完成不会在同一请求内改变候选次序，同时对下一请求恢复使用最新已发布评分。启动时缺失评分仍可冻结空的bootstrap视图，避免请求中途切换评分代际。

## 原生前缀与Cache2结算

`ResidencyLedger::Register` 返回稳定的物理成员映射；`Session::pathNodes` 缓存已提交前缀对应的Node地址，`Node::physicalMembers` 指向权威成员集合。已存在节点在后续请求中验证映射后直接复用，只有新逻辑块注册到ledger，减少重复树查找和成员复制，并在Audit中验证路径Node身份。

Cache2单独为SPLI维护未填充槽位图。分配时标记Loading槽，Ready、失败释放和回收时清除；请求End的`DiscardUnfilled`只遍历仍然Loading/Failed的槽，而不是扫描全部DRAM槽。该索引仅在Cache2挂载SPLI policy时启用，CLOCK不进入该路径。

## 正确性和验证边界

固定评分发布时序下，现有 CPU 轨迹比较覆盖排名、victim、共享前缀、Close、保护、Ready、generation、物理回执和状态账本。正常异步运行的评分发布时刻可能改变，因此不能承诺每条请求的淘汰序列完全相同；目标 frontier、事件日志与物理资格检查用于维持各自语义和安全性。来源汇总按本次成功服务的 HBM、DRAM、POSIX 互斥计数，POSIX 是逻辑来源，不等同于物理盘读取。

以下为同一物理 GPU、相同 Part1 50K 工作负载及运行配置下的各一次真实在线实验。绝对比例以全部输入 Token 为分母；输出 Token 不计入。CPU 进程树和 EngineCore 为采样窗口内累计 CPU 时间下界，GPU 利用率为采样算术平均；后台评分 CPU 为 Native 评分线程累计 CPU。并发负载和单次样本使结果不构成所有工作负载的性能保证。

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 成功 / 失败请求 | 50000 / 0 | 50000 / 0 |
| 请求吞吐（req/s） | 18.3122 | 22.0641 |
| 输入吞吐（Token/s） | 17872.35 | 21534.13 |
| Mean / P50 TTFT（ms） | 1718.04 / 1700.66 | 1421.35 / 1449.44 |
| P90 / P95 / P99 TTFT（ms） | 2204.41 / 2290.12 / 2441.24 | 1513.82 / 1535.61 / 1629.01 |
| 后台评分 CPU（s） | 437.837 | 85.903 |
| EngineCore CPU 采样下界（s） | 3475.91 | 2520.53 |
| 进程树 CPU 采样下界（s） | 3654.29 | 2686.94 |
| GPU 平均采样利用率 | 55.42% | 67.61% |
| 全层 / HBM 绝对命中率 | 80.888456% / 7.425187% | 80.888456% / 7.425187% |
| DRAM / SSD 绝对命中率 | 34.767073% / 38.696195% | 34.776778% / 38.686490% |
| 计算及重算比例 | 19.111544% | 19.111544% |

请求吞吐提高约 20.49%，Mean TTFT 降低约 17.27%，P95 降低约 32.95%，P99 降低约 33.27%。在线数据来自清理前的已验证实现；交付副本仅清理了注释，未重新进行在线运行，CPU 正确性验证另行执行。离线 CPU 回放和在线推理结果不相加。

## 源码范围

- `shared/spli/eviction.cc`、`eviction.h`：排序、候选索引、实际资格检查。
- `shared/spli/runtime.cc`、`runtime.h`：生命周期、驻留索引与事件采集。
- `shared/spli/score_events.h`：版本化事件页。
- `shared/spli/statistics.cc`、`statistics.h`：WRD 样本更新。
- `shared/spli/scoring.cc`、`scoring.h`：增量历史、后台镜像、评分和紧凑视图。
- `shared/spli/worker.h`：后台评分发布和对象生命周期。
- `shared/spli/state.cc`、`state.h`：稳定物理成员映射。
- `store/cache/v2/spli_control.h`：差异化开关、请求级评分冻结和Cache2适配。
- `store/cache/v2/cache_buffer.h`：SPLI未填充槽位图。
