# 离线实验与私有输入

> 历史资料，不是当前部署步骤。现用入口见 [部署说明](../../README.md)。

这里保留 [数据处理方法](sop-dataset-20261214.md) 和 [阶段记录](checkpoint-20261214.md)。这些脚本复现早期实验，当前桌面生产程序不读取这份实验配置。

| 工作 | tools 下的脚本 |
| --- | --- |
| 抽帧、去重、打包 | prepare_sop_1214.py、dedup_sop_tools.py、package_sop_1214.py |
| 清理标注、训练和评估 | import_side_1214.py、finetune_side_1214.py、eval_side_1214.py、replay_side_1214.py |
| 配准和点位核对 | locate_studs.py、check_registration.py、review_studs.html |
| 双路离线验证 | paired_frames_1214.py、scan_dual_1214.py、dual_events_1214.py、dual_validation_1214.py、dual_report_1214.py |
| 尖端与候选事件实验 | side_tip_1214.py、check_tip_1214.py、evaluate_tip_events_1214.py、probe_other_1214.py |

从仓库根目录运行。训练需另备 YOLOX、PyTorch、预训练权重和标注数据。历史抽帧窗口、样本划分及人工去重映射只适用于对应批次。换数据时请重新审核。

涉及私有参数的实验通过 local_1214.py 读取 datasets/private_1214/config.json。该文件仅在原工作站保存，未随仓库分发。缺少对应输入时不要填入虚构点位进行验收。

| JSON 字段 | 含义 |
| --- | --- |
| NAMES、studs、cases | 按视频索引排序的文件名、原始模板配置、人工配对样例 |
| MASKS、side_poly、side_window | 俯视多边形、侧视多边形和排除矩形两角 |
| BASE_B、EXCL_B、EXCL_BASE_B | 侧视目标及干扰点参考数组 |
| TRAIN_TIPS、clicks、CLICKS、V09 | 训练端点、局部参考点、双路验证和单段验证的手工读数 |

只在本地保存上述文件、生成的复核网页、截图、权重和视频。旧实验的候选事件不能直接用于生产放行。
