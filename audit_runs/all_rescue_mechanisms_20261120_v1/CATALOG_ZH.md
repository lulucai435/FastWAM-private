# 全部救回案例目录

7类任务、11个独立初始场景。场景ID只在源批次内有效；列出的窗口分别执行，不能组合解释。

|编号|任务|来源批次/scene|代表升级plan|固定97步数|升级后步数|165次数/总plan|平均层调用|
|---|---|---|---|---:|---:|---:|---:|
|R01|click_alarmclock|low97_rescue_20261112_v2/0|1|400|56|1/7|106.71|
|R02|click_alarmclock|low97_rescue_20261112_v2/4|1|400|56|1/7|106.71|
|R03|handover_block|low97_rescue_20261112_v2/3|1,2|800|286|2/36|100.78|
|R04|handover_block|stage_timing_shift_20261118_v1/1|5|800|293|1/37|98.84|
|R05|hanging_mug|low97_rescue_20261112_v2/8|7|900|317|1/40|98.70|
|R06|hanging_mug|skill_stage_budget_20261117_v1/1|4|900|307|1/39|98.74|
|R07|hanging_mug|stage_timing_shift_20261118_v1/3|3|900|318|1/40|98.70|
|R08|place_burger_fries|low97_rescue_20261112_v2/4|1|500|205|1/26|99.62|
|R09|put_bottles_dustbin|low97_rescue_20261112_v2/4|1|1700|834|1/105|97.65|
|R10|stack_blocks_three|low97_rescue_20261112_v2/9|1|1200|421|1/53|98.28|
|R11|turn_switch|new_task_rescue_search_20261119_v1/0|5|400|78|1/10|103.80|

首次不同动作是预算干预的直接输出差，不等于首次任务事件差异。不同模型输入可来自proprio命令差，不能直接解释为可见物理差异。
平均层调用只描述成功混合轨迹的动作计算；不是完整模型或rollout加速比。详细视频、全部窗口、输入和来源哈希见CATALOG.json。
