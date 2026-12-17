# FastWAM 动态预算与局部救回：证据总结

共 8 页，完整嵌入用户指定的固定 97 score 图、首 plan 165 / 后续 97 离线 score 图，并加入原始残差相似度图。表格与文字可编辑；图片保留原始分辨率。

- `FastWAM_动态预算与局部救回_证据总结.pptx`：演示文稿。
- `FastWAM_动态预算与局部救回_证据总结.pdf`：同源预览，不是 Office 渲染。
- `rendered/contact.jpg`：8 页总览；`slide_01.png` 至 `slide_08.png` 为逐页预览。
- `TASK_ANALYSIS.json`：12 任务的相似度与救回场景并列表。
- `SOURCE_PINS.json`：输入文件绝对路径及 SHA256。
- `CONTENT_AND_SOURCES.json`：逐页主题、来源和备注。
- `VALIDATION.json`：文件结构、页数、图像原件嵌入、布局范围等验证。

复现：在仓库根目录执行 `OPENBLAS_NUM_THREADS=1 .venv/bin/python audit_runs/dynamic_budget_evidence_deck_20261123_v1/build.py`。使用旧演示稿目录中已有的 python-pptx / PyMuPDF / 中文字体依赖，不运行 GPU 实验。

主要证据边界：

1. 原 120 场景固定 97 成功 102 条；原 18 条失败只升首 plan 后救回 7 条。原 102 条成功在该策略下未完整测试，不能报告动态策略实测 109/120。
2. 相似度图是每任务一条数据集轨迹，共 457 个离线输入，不是那 18 条失败 rollout。Task 5 的全轨迹平均最低，首 plan 并非最低；首点反而高于其后续均值。
3. 首 plan 165 图使用相同保存状态重新计分。所有 score 都有 300 项，预算提高会增加计为 1 的刷新项；更高 score 不是闭环救回的证明。
4. Task 5 的低谷和下降起点干预没有救回；平稳段 scene 2 的 plan 12–14 救回，但延长至 18 失败、同窗口补测其他三个场景均失败。较早的 scene 8 单独 plan 7 也曾成功，不能说 task 5 完全无法救回。
5. 本稿描述证据和假说，不根据少量救回标签训练/挑选分类器。
