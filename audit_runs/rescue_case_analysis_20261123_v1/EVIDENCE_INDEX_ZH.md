# 14个救回场景：视频与证据

所有plan从1起，scene从0起；同号不同批次不能合并。代表视频的帧按高层动作编号对齐，不保证两分支处在同一任务阶段。

## R01 click_alarmclock / scene0 / 原120

seed=4300000；源=low97_rescue_20261112_v2；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/click_alarmclock/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/click_alarmclock/search/episode2_randomized-false_success-true.mp4)

两支均靠近闹钟并闭爪；升级56动作成功，97持续微调至400动作失败。视频不足以确定细触点原因。 证据：既有视频分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R02 click_alarmclock / scene4 / 原120

seed=4300005；源=low97_rescue_20261112_v2；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/click_alarmclock/search/episode21_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/click_alarmclock/search/episode23_randomized-false_success-true.mp4)

同样在56动作成功；粗开闭命令与97相同，具体触点/位姿贡献未隔离。 证据：既有视频＋动作分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R03 handover_block / scene3 / 原120

seed=4300003；源=low97_rescue_20261112_v2；代表升级=[1, 2]；已成功窗口=[[1, 2]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode10_randomized-false_success-true.mp4)

97首次抓取把红块碰倾，frame56明显倾斜、68横倒；升级后保持直立并抬起。仅p1仍失败。 证据：既有视频分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R04 handover_block / scene1 / 扩展批次

seed=2026111902；源=stage_timing_shift_20261118_v1；代表升级=[5]；已成功窗口=[[1], [2], [3], [4], [5], [6], [7], [8]]。

[固定97视频](/data/code/FastWAM/audit_runs/stage_timing_shift_20261118_v1/runs/handover_block/search/episode3_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/stage_timing_shift_20261118_v1/runs/handover_block/search/episode4_randomized-false_success-true.mp4)

两支均p6接触候选、p11抬起；后续p25–31交接分岔，升级交出手释放，97双手长期闭合。后来p1及p2–8单次升级也救回。 证据：既有逐plan物理＋视频；新增首plan结果。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R05 hanging_mug / scene8 / 原120

seed=4300013；源=low97_rescue_20261112_v2；代表升级=[7]；已成功窗口=[[7]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode3_randomized-false_success-true.mp4)

两支都完成第一次取杯和中间放置；右手第二次取杯后，97在frame224–248杯倾转/落桌，升级继续挂放。 证据：既有视频分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R06 hanging_mug / scene1 / 扩展批次

seed=2026112701；源=skill_stage_budget_20261117_v1；代表升级=[4]；已成功窗口=[[1], [3], [4], [6]]。

[固定97视频](/data/code/FastWAM/audit_runs/skill_stage_budget_20261117_v1/runs/hanging_mug/search/episode3_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/skill_stage_budget_20261117_v1/runs/hanging_mug/search/episode4_randomized-false_success-true.mp4)

两支首次接触p6、抬起p10相同；97在p39挂放释放附近掉杯，升级成功。后来p1也成功。 证据：既有物理＋视频；新增首plan结果。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R07 hanging_mug / scene3 / 扩展批次

seed=2026122100；源=stage_timing_shift_20261118_v1；代表升级=[3]；已成功窗口=[[1], [3], [4], [5], [6]]。

[固定97视频](/data/code/FastWAM/audit_runs/stage_timing_shift_20261118_v1/runs/hanging_mug/search/episode9_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/stage_timing_shift_20261118_v1/runs/hanging_mug/search/episode10_randomized-false_success-true.mp4)

两支首次取杯都成功；p26–30第二次取杯时序和物体位置分开，最终97掉杯。后来p1也成功。 证据：既有物理＋视频；新增首plan结果。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R08 place_burger_fries / scene4 / 原120

seed=4300004；源=low97_rescue_20261112_v2；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/place_burger_fries/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/place_burger_fries/search/episode2_randomized-false_success-true.mp4)

两支都取起汉堡；97在frame124–126放置/释放附近物体丢失，升级完成两物放置。视频不能确认唯一掉落/碰撞机制。 证据：既有视频分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R09 put_bottles_dustbin / scene4 / 原120

seed=4300005；源=low97_rescue_20261112_v2；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/put_bottles_dustbin/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/put_bottles_dustbin/search/episode2_randomized-false_success-true.mp4)

明显失败到第三瓶交接才出现：97在frame616–632从持瓶到落桌；升级保持持瓶并成功。 证据：既有视频分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R10 stack_blocks_three / scene9 / 原120

seed=4300009；源=low97_rescue_20261112_v2；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/stack_blocks_three/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/stack_blocks_three/search/episode2_randomized-false_success-true.mp4)

两支frame320都有绿块叠在红块上；97在324–328结构倾倒/分离，升级保持两层并完成三层。 证据：既有视频分析。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R11 turn_switch / scene0 / 扩展批次

seed=2026210000；源=new_task_rescue_search_20261119_v1；代表升级=[5]；已成功窗口=[[5], [5, 6, 7, 8], [6, 7, 8, 9]]。

[固定97视频](/data/code/FastWAM/audit_runs/cross_task_budget_pilot_20261119_v1/runs/turn_switch/search/episode0_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/new_task_rescue_search_20261119_v1/runs/turn_switch/search/episode0_randomized-false_success-true.mp4)

两支p6出现接触候选；升级在78动作达到成功，97未达到角度。只p5成功，p5–6失败；全165也失败。 证据：既有物理＋视频；本轮核对追加预算分支。

[旧视频对照图索引](../all_rescue_mechanisms_20261120_v1/EVIDENCE_INDEX_ZH.md)

## R12 click_alarmclock / scene6 / 原120

seed=4300007；源=first_plan_original120；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/corrected_budget_sr_20261109_v1/runs/click_alarmclock/terminal_plain_b97_cg/episode6_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/first_plan_full120_20261120_v1/runs/click_alarmclock/search/episode4_randomized-false_success-true.mp4)

本轮视频：48–56动作均在闹钟上方接近按压；升级56动作成功，97在80及399仍停留/微调。精确几何差异未确认。 证据：本轮视频；旧97无动作向量。

[R12_00](evidence/R12_00.jpg) · [R12_01](evidence/R12_01.jpg)

## R13 hanging_mug / scene2 / 原120

seed=4300006；源=mug_similarity_onset_20261122_v1；代表升级=[12, 13, 14]；已成功窗口=[[12, 13, 14]]。

[固定97视频](/data/code/FastWAM/audit_runs/mug_similarity_rescue_20261122_v1/runs/hanging_mug/search/episode1_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/mug_similarity_onset_20261122_v1/runs/hanging_mug/search/episode10_randomized-false_success-true.mp4)

本轮视频：frame88–112杯已被抬起；两支之后均中间放置、右手再取杯并移向挂架。frame300仍在挂放，316时97杯落桌，升级317动作成功。 证据：本轮视频＋同状态动作；p12–18反例。

[R13_00](evidence/R13_00.jpg) · [R13_01](evidence/R13_01.jpg) · [R13_02](evidence/R13_02.jpg) · [R13_03](evidence/R13_03.jpg)

## R14 put_bottles_dustbin / scene6 / 原120

seed=4300008；源=first_plan_original120；代表升级=[1]；已成功窗口=[[1]]。

[固定97视频](/data/code/FastWAM/audit_runs/corrected_budget_sr_20261109_v1/runs/put_bottles_dustbin/terminal_plain_b97_cg/episode6_randomized-false_success-false.mp4) · [局部165视频](/data/code/FastWAM/audit_runs/first_plan_full120_20261120_v1/runs/put_bottles_dustbin/search/episode5_randomized-false_success-true.mp4)

本轮视频：97的黄瓶在384直立、400倒下，432–464继续移动，480起离开头部视野，最终未成功。升级分支黄瓶也曾倒下，但640仍在桌面、720被再抓取，802动作成功。不能直接断言旧分支物体落在地面或精确最终位置。 证据：本轮头部/腕部视频；旧97无动作向量。

[R14_00](evidence/R14_00.jpg) · [R14_01](evidence/R14_01.jpg) · [R14_02](evidence/R14_02.jpg) · [R14_03](evidence/R14_03.jpg) · [R14_full_0](evidence/R14_full_0.jpg) · [R14_full_1](evidence/R14_full_1.jpg) · [R14_full_2](evidence/R14_full_2.jpg) · [R14_low_yellow_track](evidence/R14_low_yellow_track.jpg)

