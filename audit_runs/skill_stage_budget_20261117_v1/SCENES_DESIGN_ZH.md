# 新场景与评估入口

本轮使用两个任务：`handover_block` 和 `hanging_mug`，各选择三个新初始场景。种子分别从 `2026111700`、`2026112700` 开始升序尝试，每任务最多检查1000个候选。以原生专家规划及任务成功检查为准；只对专家不合格、已知原生抓取规划失败和不稳定初始化作排除。意外运行异常停止，不被当作场景失败跳过。

首个专家通过且可重建的场景作为scene0，scene1从scene0已保存种子加1开始，scene2同理。选择过程不读取策略成败；某一策略失败不会更换场景或停止其他组。每场景顺序固定为 fixed97、acquire_once、transport_once，同任务case编号为0至8。因此两个任务合计18条rollout。

## 重放与恢复

专家通过后重新建立环境。保留专家完成后的Python/NumPy/Torch CPU RNG作为setup RNG，重新setup_demo，生成并固定语言指令，随后由新sr_adapter.check_scene保存canonical：初始三相机及proprio哈希、actor位姿、episode_info、setup RNG和rollout RNG。所有三组共享同一个 `pairs/<task>/<scene_id>.json`。

已有canonical时不再运行专家或重新选指令。恢复setup RNG并重建，check_scene核对初始观测、actor、种子和指令，再恢复rollout RNG。已有完整episode通过common.load_episode验证后跳过；部分失败episode重新使用原canonical。canonical不能因为策略失败或运行异常被替换。

`pairs/<task>/ADMISSION.jsonl`按候选记录开始、专家接受/排除、重建排除和canonical保存事件。重启时从连续已明确排除种子之后继续；只写了开始或专家接受、还没有canonical的候选重新尝试。已有scene的下一场景起始种子只从canonical读取。该日志不包含用于选择的策略结果。

## 文件与边界

- `robotwin_root/script/eval_policy.py`：新的eval入口，三个组全跑，不含旧的成败重现筛选或窗口搜索。
- `scene_admission.py`：只处理顺序、排除日志、已知专家异常；本身不读GPU或环境。
- `setup_robotwin.py`：建立共享资源链接和新script目录，不改旧实验。
- `robotwin_root/script/test_render.py`：新副本；渲染失败抛出异常，避免旧脚本exit(0)造成误报成功。
- `scene_state.py`：原恢复函数的独立副本。当前两任务无额外expert初始化状态要恢复。

本次只完成代码与CPU检查。实际场景种子与canonical SHA256在首次运行时产生；不是从旧成功/失败轨迹筛选的场景。资源目录assets/envs/policy等仍指向原共享只读源码，阶段适配器由新PYTHONPATH入口导入。
