# 97→165预算位置搜索：全部54个实际尝试

第几次plan从1起算；原始plan编号从0起算。每一行是一条独立从相同初始场景运行的rollout，仅列出的位置用165，其余用97。成功/失败指整个rollout的最终结果。

覆盖6个任务、10个初始状态：8个救回状态、2个成功基线对照。主搜索44个升级方案，补充对照10个；未运行的预定方案不列为失败。找到救回后提前停止，不保证穷举或最优。

特别说明：handover_block scene3的成功方案是p0+p1，第1和第2次都升级；单独p1未测。此前plan1配对视频来自p0升级失败与p0+p1升级成功，二者共同前缀p0已是165。

|任务|scene|类型|第几次plan用165（1起算）|原始编号（0起算）|最终结果|原始视频|
|---|---:|---|---|---|---|---|
|click_alarmclock|0|救回搜索|1|p0|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/click_alarmclock/search/episode2_randomized-false_success-true.mp4)|
|click_alarmclock|4|救回搜索|1|p0|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/click_alarmclock/search/episode23_randomized-false_success-true.mp4)|
|place_burger_fries|4|救回搜索|1|p0|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/place_burger_fries/search/episode2_randomized-false_success-true.mp4)|
|handover_block|3|救回搜索|1|p0|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode2_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|6|p5|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode3_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|11|p10|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode4_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|16|p15|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode5_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|22|p21|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode6_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|27|p26|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode7_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|32|p31|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode8_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|37|p36|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode9_randomized-false_success-false.mp4)|
|handover_block|3|救回搜索|1、2|p0、p1|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/handover_block/search/episode10_randomized-false_success-true.mp4)|
|hanging_mug|8|救回搜索|1|p0|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode2_randomized-false_success-false.mp4)|
|hanging_mug|8|救回搜索|7|p6|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode3_randomized-false_success-true.mp4)|
|hanging_mug|9|救回搜索|1|p0|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode24_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|7|p6|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode25_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|12|p11|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode26_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|18|p17|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode27_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|24|p23|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode28_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|30|p29|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode29_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|35|p34|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode30_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|41|p40|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode31_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|1、2|p0、p1|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode32_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|7、8|p6、p7|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode33_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|12、13|p11、p12|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode34_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|18、19|p17、p18|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode35_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|24、25|p23、p24|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode36_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|30、31|p29、p30|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode37_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|35、36|p34、p35|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode38_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|41、42|p40、p41|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode39_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|1、2、3、4|p0、p1、p2、p3|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode40_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|13、14、15、16|p12、p13、p14、p15|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode41_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|26、27、28、29|p25、p26、p27、p28|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode42_randomized-false_success-false.mp4)|
|hanging_mug|9|救回搜索|38、39、40、41|p37、p38、p39、p40|未救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode43_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|1、2|p0、p1|升级后失败|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode46_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|11、12|p10、p11|升级后失败|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode47_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|20、21|p19、p20|升级后失败|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode48_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|29、30|p28、p29|保持成功|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode49_randomized-false_success-true.mp4)|
|hanging_mug|3|成功基线对照|1、2|p0、p1|升级后失败|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode52_randomized-false_success-false.mp4)|
|hanging_mug|3|成功基线对照|11、12|p10、p11|升级后失败|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode53_randomized-false_success-false.mp4)|
|hanging_mug|3|成功基线对照|21、22|p20、p21|保持成功|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode54_randomized-false_success-true.mp4)|
|hanging_mug|3|成功基线对照|32、33|p31、p32|升级后失败|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/hanging_mug/search/episode55_randomized-false_success-false.mp4)|
|put_bottles_dustbin|4|救回搜索|1|p0|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/put_bottles_dustbin/search/episode2_randomized-false_success-true.mp4)|
|stack_blocks_three|9|救回搜索|1|p0|救回|[视频](/data/code/FastWAM/audit_runs/low97_rescue_20261112_v2/runs/stack_blocks_three/search/episode2_randomized-false_success-true.mp4)|
|hanging_mug|0|成功基线对照|1|p0|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode2_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|2|p1|保持成功|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode3_randomized-false_success-true.mp4)|
|hanging_mug|0|成功基线对照|11|p10|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode4_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|21|p20|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode5_randomized-false_success-false.mp4)|
|hanging_mug|0|成功基线对照|30|p29|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode6_randomized-false_success-false.mp4)|
|hanging_mug|3|成功基线对照|1|p0|保持成功|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode9_randomized-false_success-true.mp4)|
|hanging_mug|3|成功基线对照|2|p1|保持成功|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode10_randomized-false_success-true.mp4)|
|hanging_mug|3|成功基线对照|11|p10|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode11_randomized-false_success-false.mp4)|
|hanging_mug|3|成功基线对照|22|p21|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode12_randomized-false_success-false.mp4)|
|hanging_mug|3|成功基线对照|33|p32|升级后失败|[视频](/data/code/FastWAM/audit_runs/rescue_signal_guards_20261112_v1/runs/hanging_mug/search/episode13_randomized-false_success-false.mp4)|

合计：54个升级方案中，7个救回、29个未救回、5个保持成功、13个升级后失败。这些是事后选择场景中的搜索结果，不能当作部署策略的SR。

救回的7个状态中，5个只升级第1次，1个升级前2次，1个只升级第7次。原始数据与来源哈希见同目录SOURCE_INDEX.json；CSV包含每条episode和视频的完整路径。
