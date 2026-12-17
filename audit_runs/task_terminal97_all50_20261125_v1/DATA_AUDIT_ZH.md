# 50 个原生任务与标定数据核对

数据集有 27,500 条示范，50 个原生任务各占连续的 550 条。任务按 PROTOCOL.json 中的任务顺序排列。对每段取第 0、25、50、…、525、549 条示范，并将每条的前 6 个指令与全部原生任务的 seen/unseen 模板做完整字符串匹配。50 段共核对 6,900 个指令，全部匹配该段任务。每段得分最高的模板组都唯一对应一个原生任务。为检查段内是否夹入其他任务，又遍历全部 27,500 条示范，每条前 6 个指令均能匹配该段的原生任务模板（165,000/165,000）。完整计数见 POPULATION_AUDIT.json。另对最终入选的 700 条示范逐条比较任务模板，必要时使用该条的全部指令消除并列。

另核对了 global_dynamic_cache_20261025_v1/COHORT.json 中按旧 task_block 标注的离线示范。按示范条数，训练集 12/12 标签正确，验证集 10/12 正确，测试集 21/36 正确。该批验证与测试数据按任务解读时需要校正标签。仿真闭环 SR 由调用的原生任务环境与回合结果记录；离线标签校正不直接改变既有仿真记录的成功或失败。

旧的 16 任务抽样将每 500 条示范当作一段。段边缘可能落入相邻任务。224 条示范中发现 56 条标签偏移，涉及 10 个任务。校正时保留 99 条标定示范和 69 条离线验证示范。原先的 12 条完整轨迹折线图逐条核对后，12 个任务标签均正确。

| 原标签 | 混入的原生任务 | 旧标定需替换条数（每任务 8 条） | 旧验证需替换条数（每任务 6 条） |
|---|---|---:|---:|
| beat_block_hammer | blocks_ranking_rgb | 7 | 5 |
| blocks_ranking_rgb | blocks_ranking_size | 6 | 5 |
| click_alarmclock | click_bell | 2 | 3 |
| move_playingcard_away | move_stapler_pad | 2 | 3 |
| open_laptop | open_microwave | 1 | 3 |
| open_microwave | pick_diverse_bottles | 2 | 1 |
| place_burger_fries | place_can_basket | 2 | 2 |
| press_stapler | put_bottles_dustbin | 4 | 0 |
| stack_blocks_three | stack_blocks_two | 2 | 3 |
| stamp_seal | turn_switch | 1 | 2 |

新的两种 97 表共用相同的 400 条标定示范，每个任务 8 条，每条取早、中、晚 3 帧，共 1,200 个状态。另预留独立的 300 条示范检查离线误差，每个任务 6 条。补样按固定种子抽取，不使用模型结果或成功标签。复用旧的 297 个标定状态和 207 个验证状态时，逐文件检查 SHA-256，并将保存的完整提示词与原始 parquet 对应帧的 task_index 映射所得指令比对。闭环 SR 单独在仿真器的配对初始场景测量。

任务边界与模板计数见 TASK_BLOCKS.json，每条旧示范的检查结果见 LEGACY_EPISODE_AUDIT.json。COHORT.json 给出所有标定和验证示范及其帧。每任务准备完成后，inputs/calibration/任务名/INPUTS.json 记录输入文件及哈希。

运行 verify_inputs.py calibration 可逐一复核全部标定输入，结果保存在 inputs/calibration/VERIFIED.json。旧 16 任务独立离线验证输入的复核记录位于 inputs/validation/VERIFIED_old16.json。
