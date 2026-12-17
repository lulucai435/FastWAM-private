# 首次 plan 升预算救回：5 个场景的事件复核

结论：这 5 例不能统一解释成“第一次接近/抓取更准”。闹钟是短程触碰成功条件的细微分歧；另外 3 类任务都已经完成最初抓取，明显失败出现在后续汉堡放置、第三瓶交接、第二块叠放后的撤离。实际加预算均为 **p1**，下面列出的失败 plan 是后续事件发生位置，不能当成已验证有效的预算触发点。

只使用已有 episode、视频及任务原生成功条件，没有启动新模型/仿真。全部 5 对已核对 scene、配对哈希及首输入哈希相同；baseline 全程 97，成功分支仅 p1 为 165、之后均为 97。机器可读路径、哈希、事件注释见 [cold_start_events.json](cold_start_events.json)。

| 任务 / scene | 真 fixed97 → 单 p1 升级 | 已确认两支都完成的早期事件 | 随后可见的失败分歧 | 失败事件位置 |
|---|---|---|---|---|
| click_alarmclock / 0 | ep0 失败 400步 → ep2 成功56步 | 都接近闹钟顶部并闭爪 | 升级支触发原生成功，低预算支没有；视频无法辨明具体接触条件差异 | 成功分歧在命令56，约 p7；不是可见掉落 |
| click_alarmclock / 4 | ep21 失败400步 → ep23 成功56步 | 同上 | 同上；低支后续停留在闹钟上方，至400步仍未触发 | 同上 |
| place_burger_fries / 4 | ep0 失败500步 → ep2 成功205步 | 两支都夹起汉堡并搬到托盘，f124仍夹持 | 固定97在 f124–126 间汉堡突然不再可见，之后托盘只有薯条；升级支汉堡留在托盘 | p16 内 |
| put_bottles_dustbin / 4 | ep0 失败1700步 → ep2 成功834步 | 两支已处理前两瓶并进入第三瓶操作 | 第三瓶交接时，低支 f616仍持瓶，f624掉到桌面，f632横躺；直到 f1699仍未收回；升级支完成第三瓶移入 | p78 内；两支事件进度已不同 |
| stack_blocks_three / 9 | ep0 失败1200步 → ep2 成功421步 | 都拿起红块、放好红块，再将绿块叠在红块上 | f320仍是两层，低支 f324倾倒/分离，f328绿块落桌；升级支保持两层并叠蓝块 | p41 内，撤离/转向蓝块附近 |

## 闹钟：不能凭视频把原生成功差异写成明显抓取错误

任务不是拿起闹钟。`click_alarmclock.py:80` 检查：对应一侧夹爪闭合，且夹爪与闹钟的接触点距离指定接触点在每个坐标轴均小于 3 cm，成功后锁存。两支在 f24–56 的外观动作很接近；升级支在第56条命令成功，固定97直到400条仍失败。末段低支均已处于闹钟上方而没有再次完成成功判定。

现有视频无法分开“没有形成接触”“接触位置未达阈值”“闭合状态未达精确条件”这几种情况。两场景均标记为 **原生判据分歧已确认、精确物理原因不确定**，不能写成“p1 修好了第一次抓取”。

证据：[scene0 接触阶段](evidence/cold_start/click_alarmclock_scene0_early1.jpg)、[scene0 后续](evidence/cold_start/click_alarmclock_scene0_early2.jpg)、[scene0 末段](evidence/cold_start/click_alarmclock_scene0_later1.jpg)；[scene4 接触阶段](evidence/cold_start/click_alarmclock_scene4_early1.jpg)、[scene4 后续](evidence/cold_start/click_alarmclock_scene4_early2.jpg)、[scene4 末段](evidence/cold_start/click_alarmclock_scene4_later1.jpg)。

## 汉堡薯条：抓取成功，汉堡在放置/释放附近丢失

f96–124 两支的汉堡都在左夹爪中并已搬至托盘上方。f124→126，低支汉堡突然从可见夹爪/托盘区域消失，升级支仍有汉堡；f160升级支已将其留在托盘。低支之后完成薯条放置，但 f499 末帧托盘仍没有可见汉堡。

原生 `place_burger_fries.py:125` 要求汉堡、薯条各自与托盘对应目标点的 xy 距离小于8 cm，且双夹爪张开。视频支持失败发生在汉堡放置附近，**不支持指定其跌落方向，也不能排除仿真碰撞、穿透或弹出**；突然消失应保留为不确定原因，不能编成平滑掉落。

证据：[f120/122/124 两支持物](evidence/cold_start/place_burger_fries_event1.jpg)、[f126/128/136 分歧](evidence/cold_start/place_burger_fries_event2.jpg)、[托盘及最终结果](evidence/cold_start/place_burger_fries_event3.jpg)。

## 三瓶入桶：第三瓶交接失手，失败并非第一瓶抓取

两支 f80 已搬起第一瓶；f128 可见第一瓶在桶内区域；随后均搬运黄色第二瓶，f400 时只剩第三瓶可乐待处理。之后节奏出现差异，不能把同一帧号当作相同任务阶段。低支 f616 正在双臂之间交接可乐，f624瓶子掉落，f632 横躺桌面。之后持续尝试恢复，f1699仍躺在桌面。升级支继续持物、换手，834条命令时满足原生成功条件。

原生 `put_bottles_dustbin.py:145` 要求三瓶全部进入指定 xy 桶区，且 z 在0.2–0.7 m之间。这里可明确观察到 **第三物体交接失手与未恢复**，但无法仅凭视频断言是哪根手指或哪一个夹爪命令造成掉落。

证据：[前两瓶操作1](evidence/cold_start/put_bottles_dustbin_scene4_later0.jpg)、[前两瓶操作2](evidence/cold_start/put_bottles_dustbin_scene4_later1.jpg)、[f616/624/632 第三瓶掉落](evidence/cold_start/put_bottles_dustbin_event1.jpg)、[f800/833/1699 未恢复](evidence/cold_start/put_bottles_dustbin_event3.jpg)。

## 三块堆叠：已叠成两层，在撤离/换目标时失稳

两支完成第一块红块抓放，之后将绿色第二块叠在红块上。f304、312、320 两支都可见红绿两层。低支 f324 两块倾倒/分离，f328绿块已落桌；升级支 f324也有轻微姿态扰动，但随后保持两层。两支都继续拿蓝块，低支已失去正确支撑结构，最终 f1199三块均散在桌面；升级支421条命令成功。

原生 `stack_blocks_three.py:122` 逐轴检查绿相对红、蓝相对绿均应高5 cm，位置误差阈值为 `[2.5,2.5,1.2] cm`，并要求双夹爪张开。失败事件与夹爪撤离、转向蓝块重合；视频提示物体/夹爪近距离相互作用，但未恢复接触力记录，故只写 **撤离/下一次抓取转换时的叠放失稳**，不写已经证明夹爪撞翻。

证据：[f304/312/320 两层](evidence/cold_start/stack_blocks_three_event0.jpg)、[f324/328/332 失稳分歧](evidence/cold_start/stack_blocks_three_event1.jpg)、[f420与最终结果](evidence/cold_start/stack_blocks_three_event3.jpg)。

## 对动态预算解释的约束

这些配对证明：一次很早的预算变化能够改变后续闭环结果；它们没有证明每个 scene 的 p1 都是唯一/最优触发时刻，更没有证明在上表的失败事件前升预算一定救回。可以提取的候选状态应覆盖接触落点、持物保持、交接、放置后稳定性和撤离碰撞风险，不能仅标“首次接近”。若给训练样本做事件标签，应将“预算实际介入 p1”和“后续失败阶段”分开保留。

时间口径：f 是录像帧号/已执行命令数，**不是物理秒**；每完整plan执行8条命令，p1执行1–8条，p16执行121–128条。可见事件区间来自抽帧检查，是首个已确认的类别性失败现象，并非声称两轨迹此前完全一致。

复现抽帧：`.venv/bin/python audit_runs/all_rescue_mechanisms_20261120_v1/cold_start_events.py`；细化事件：同脚本添加 `--details`。脚本只读原始episode和视频，输出本目录。
