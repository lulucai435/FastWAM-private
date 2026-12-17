# 同场景时刻对照

5个已暴露开发场景，每个补齐p2～p8单次165、其余97的完整网格；引用8条已有相同窗口，新跑27条。成功后仍继续所有窗口。不是自动信号策略或新场景SR测试。

来源pair字节保留，原始scene ID与本地cohort ID分开；初始位置扰动沿用源代码，逐plan当前输入、动作、StageObserver哈希在第一次升级前严格一致。source_control必须全97，允许其成功或失败；没有全165对照也合法。

冻结预测只在结束后评分，不影响执行；每task结束和全部完成时自动生成SIGNAL_PREDICTIONS结果。新增actual_arm_qpos独立记录实际臂关节，不改变源stage schema/hash。

启动：`python launch_local.py local_20261119_01`。重启使用新的attempt名字，已通过完整校验的episode跳过；旧源目录不写。

本地运行沿用H10080GB、原CUDA/图形环境、cuDNN9、libffi7；inductor/triton缓存通过symlink复用。
