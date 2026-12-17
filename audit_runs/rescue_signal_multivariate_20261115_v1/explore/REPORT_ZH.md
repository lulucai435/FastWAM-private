# 互信息、相似度与聚类：开发集探索

使用已有状态，不新增模型推理。下面的 PCA/聚类在完整队列上无标签拟合，只描述这些状态的几何结构；不供分类器交叉验证使用，也不代表泛化效果。

## 互信息

标量特征若至多三个不同值，直接按类别编码，保留稀少的二元事件；否则固定分成三个分位箱（不拆分相同值，重复边界去重）。计算与“加预算救回”的经验互信息，单位 bits。有害状态保留在邻居、聚类组成中。按 task/scene 保留救回数量，枚举全部不同标签配置，包含观测配置一次。

|队列|状态数|可枚举配置|最小尾部比例|
|---|---:|---:|---:|
|all|42|18|0.055556|
|history|32|8|0.125000|

尾部比例不是独立显著性结论：同场景的不同 plan 存在时间/阶段关系，交换性未得到保证。最大值对照只覆盖本轮队列内候选特征，不覆盖此前探索次数或事后决定采用的表示。

|特征组|队列|候选特征数|最高经验 MI（探索排名）|对应特征|队列候选最大值尾部比例|
|---|---|---:|---:|---|---:|
|phase|all|0|—|控制组，仅逐列报告|—|
|task_phase|all|0|—|控制组，仅逐列报告|—|
|video_static|all|15|0.197869|video.k_rms.band0|1.000000|
|routing_mi|all|12|0.197869|routing_mi.query_token.band1|1.000000|
|world_action_heads|all|315|0.316689|action_read.camera_mass.band0.head0.camera1|0.944444|
|history_phase|history|0|—|控制组，仅逐列报告|—|
|history_video|history|21|0.111688|history.q_novelty.band0|1.000000|
|history_world_action|history|681|0.111688|history.q_novelty.band0|1.000000|

上表列最高 MI 只为展示探索范围，不将它选成有效信号；完整逐列值和最大值对照见 mi_features.csv。

## 相似度与聚类

只对信号列做全队列标准化和 PCA3，纯控制组使用其全部列。近邻按 PCA 欧氏距离取 3 个，排除同 task/scene；同时给出完整标准化特征的 cosine。kmeans 固定 k=3、20 次起点、固定 seed，仅按最小 SSE 选起点；不按标签调 k。

### phase

PCA3 解释方差 100.000%；聚类与三类结果的描述性 MI=0.309473 bits，与任务 MI=0.289569 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|24|{"0": 18, "-1": 6}|{"handover_block": 6, "hanging_mug": 18}|{"handover_block/3": 6, "hanging_mug/9": 12, "hanging_mug/0": 3, "hanging_mug/3": 3}|[10, 15, 21, 26, 31, 36, 11, 17, 23, 29, 34, 40, 12, 18, 24, 30, 35, 41, 10, 20, 29, 10, 21, 32]|
|1|8|{"0": 6, "1": 2}|{"handover_block": 2, "hanging_mug": 6}|{"handover_block/3": 2, "hanging_mug/8": 1, "hanging_mug/9": 3, "hanging_mug/0": 1, "hanging_mug/3": 1}|[5, 1, 6, 6, 1, 7, 1, 1]|
|2|10|{"1": 5, "0": 4, "-1": 1}|{"click_alarmclock": 2, "handover_block": 1, "hanging_mug": 4, "place_burger_fries": 1, "put_bottles_dustbin": 1, "stack_blocks_three": 1}|{"click_alarmclock/0": 1, "click_alarmclock/4": 1, "handover_block/3": 1, "hanging_mug/8": 1, "hanging_mug/9": 1, "place_burger_fries/4": 1, "put_bottles_dustbin/4": 1, "stack_blocks_three/9": 1, "hanging_mug/0": 1, "hanging_mug/3": 1}|[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]|

救回状态的跨场景最近邻：

- click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=0）；hanging_mug_0008_p0000_55f657ae7f30b7ef46ec（δ=+0, p0, d=0）
- click_alarmclock_0004_p0000_8f89de3d9035540d6bed：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=0）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=0）；hanging_mug_0008_p0000_55f657ae7f30b7ef46ec（δ=+0, p0, d=0）
- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=0）；hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=0）；hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=0）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=0）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=0.09556）；handover_block_0003_p0005_e0124d318ee8b5b82865（δ=+0, p5, d=0.1103）
- place_burger_fries_0004_p0000_f87053bfab996e3e51cb：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=0）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=0）
- put_bottles_dustbin_0004_p0000_25213828dd0ab150e756：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=0）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=0）
- stack_blocks_three_0009_p0000_b65253d0c45d4649dd35：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=0）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=0）

### task_phase

PCA3 解释方差 65.628%；聚类与三类结果的描述性 MI=0.257901 bits，与任务 MI=1.019351 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|24|{"1": 1, "0": 17, "-1": 6}|{"hanging_mug": 24}|{"hanging_mug/8": 1, "hanging_mug/9": 15, "hanging_mug/0": 4, "hanging_mug/3": 4}|[6, 6, 11, 17, 23, 29, 34, 40, 1, 7, 12, 18, 24, 30, 35, 41, 1, 10, 20, 29, 1, 10, 21, 32]|
|1|9|{"0": 8, "1": 1}|{"handover_block": 9}|{"handover_block/3": 9}|[0, 5, 10, 15, 21, 26, 31, 36, 1]|
|2|9|{"1": 5, "0": 3, "-1": 1}|{"click_alarmclock": 2, "hanging_mug": 4, "place_burger_fries": 1, "put_bottles_dustbin": 1, "stack_blocks_three": 1}|{"click_alarmclock/0": 1, "click_alarmclock/4": 1, "hanging_mug/8": 1, "hanging_mug/9": 1, "place_burger_fries/4": 1, "put_bottles_dustbin/4": 1, "stack_blocks_three/9": 1, "hanging_mug/0": 1, "hanging_mug/3": 1}|[0, 0, 0, 0, 0, 0, 0, 0, 0]|

救回状态的跨场景最近邻：

- click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=8.429e-08）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=4.449）；hanging_mug_0008_p0000_55f657ae7f30b7ef46ec（δ=+0, p0, d=4.453）
- click_alarmclock_0004_p0000_8f89de3d9035540d6bed：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=8.429e-08）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=4.449）；hanging_mug_0008_p0000_55f657ae7f30b7ef46ec（δ=+0, p0, d=4.453）
- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=3.22）；hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=3.22）；hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=3.22）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=0）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=0.05393）；hanging_mug_0000_p0010_3980cc3ac26eb6255c3f（δ=-1, p10, d=0.1825）
- place_burger_fries_0004_p0000_f87053bfab996e3e51cb：put_bottles_dustbin_0004_p0000_25213828dd0ab150e756（δ=+1, p0, d=0）；stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=8.429e-08）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=3.432）
- put_bottles_dustbin_0004_p0000_25213828dd0ab150e756：place_burger_fries_0004_p0000_f87053bfab996e3e51cb（δ=+1, p0, d=0）；stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=0）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=3.432）
- stack_blocks_three_0009_p0000_b65253d0c45d4649dd35：put_bottles_dustbin_0004_p0000_25213828dd0ab150e756（δ=+1, p0, d=0）；place_burger_fries_0004_p0000_f87053bfab996e3e51cb（δ=+1, p0, d=8.429e-08）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=3.432）

### video_static

PCA3 解释方差 88.285%；聚类与三类结果的描述性 MI=0.096301 bits，与任务 MI=0.380182 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|15|{"1": 5, "0": 9, "-1": 1}|{"click_alarmclock": 2, "handover_block": 2, "hanging_mug": 9, "place_burger_fries": 1, "stack_blocks_three": 1}|{"click_alarmclock/0": 1, "click_alarmclock/4": 1, "handover_block/3": 2, "hanging_mug/8": 1, "hanging_mug/9": 4, "place_burger_fries/4": 1, "stack_blocks_three/9": 1, "hanging_mug/0": 2, "hanging_mug/3": 2}|[0, 0, 0, 1, 0, 0, 40, 1, 41, 0, 0, 0, 1, 0, 1]|
|1|15|{"0": 11, "1": 1, "-1": 3}|{"handover_block": 7, "hanging_mug": 7, "put_bottles_dustbin": 1}|{"handover_block/3": 7, "hanging_mug/9": 4, "put_bottles_dustbin/4": 1, "hanging_mug/0": 1, "hanging_mug/3": 2}|[5, 10, 15, 21, 26, 31, 36, 29, 34, 30, 35, 0, 29, 10, 32]|
|2|12|{"1": 1, "0": 8, "-1": 3}|{"hanging_mug": 12}|{"hanging_mug/8": 1, "hanging_mug/9": 8, "hanging_mug/0": 2, "hanging_mug/3": 1}|[6, 6, 11, 17, 23, 7, 12, 18, 24, 10, 20, 21]|

救回状态的跨场景最近邻：

- click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=2.229）；place_burger_fries_0004_p0000_f87053bfab996e3e51cb（δ=+1, p0, d=2.36）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=2.778）
- click_alarmclock_0004_p0000_8f89de3d9035540d6bed：stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=0.9937）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=1.705）；hanging_mug_0000_p0000_7fa733a969426658e429（δ=-1, p0, d=1.971）
- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=1.443）；hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=1.474）；hanging_mug_0003_p0000_7e551ede2ca4ee2a8783（δ=+0, p0, d=1.501）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=0.3407）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=1.228）；hanging_mug_0009_p0023_d4691604d885ec0e99a3（δ=+0, p23, d=1.345）
- place_burger_fries_0004_p0000_f87053bfab996e3e51cb：handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=1.595）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=2.028）；stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=2.103）
- put_bottles_dustbin_0004_p0000_25213828dd0ab150e756：hanging_mug_0009_p0035_d927240f774b95783727（δ=+0, p35, d=0.6507）；handover_block_0003_p0026_14d5d7137a8b6225b38b（δ=+0, p26, d=0.7624）；hanging_mug_0009_p0034_cb13cd0f51cb83ed22d5（δ=+0, p34, d=0.8227）
- stack_blocks_three_0009_p0000_b65253d0c45d4649dd35：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0.9937）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=1.89）；place_burger_fries_0004_p0000_f87053bfab996e3e51cb（δ=+1, p0, d=2.103）

### routing_mi

PCA3 解释方差 75.832%；聚类与三类结果的描述性 MI=0.226206 bits，与任务 MI=0.301540 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|10|{"1": 5, "0": 4, "-1": 1}|{"click_alarmclock": 2, "handover_block": 1, "hanging_mug": 4, "place_burger_fries": 1, "put_bottles_dustbin": 1, "stack_blocks_three": 1}|{"click_alarmclock/0": 1, "click_alarmclock/4": 1, "handover_block/3": 1, "hanging_mug/8": 1, "hanging_mug/9": 1, "place_burger_fries/4": 1, "put_bottles_dustbin/4": 1, "stack_blocks_three/9": 1, "hanging_mug/0": 1, "hanging_mug/3": 1}|[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]|
|1|20|{"0": 16, "1": 2, "-1": 2}|{"handover_block": 4, "hanging_mug": 16}|{"handover_block/3": 4, "hanging_mug/8": 1, "hanging_mug/9": 11, "hanging_mug/0": 2, "hanging_mug/3": 2}|[5, 10, 21, 1, 6, 6, 11, 17, 23, 40, 1, 7, 18, 24, 35, 41, 1, 10, 1, 10]|
|2|12|{"0": 8, "-1": 4}|{"handover_block": 4, "hanging_mug": 8}|{"handover_block/3": 4, "hanging_mug/9": 4, "hanging_mug/0": 2, "hanging_mug/3": 2}|[15, 26, 31, 36, 29, 34, 12, 30, 20, 29, 21, 32]|

救回状态的跨场景最近邻：

- click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0.2174）；hanging_mug_0003_p0000_7e551ede2ca4ee2a8783（δ=+0, p0, d=0.284）；hanging_mug_0000_p0000_7fa733a969426658e429（δ=-1, p0, d=0.3062）
- click_alarmclock_0004_p0000_8f89de3d9035540d6bed：place_burger_fries_0004_p0000_f87053bfab996e3e51cb（δ=+1, p0, d=0.1803）；click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=0.2174）；hanging_mug_0000_p0000_7fa733a969426658e429（δ=-1, p0, d=0.3409）
- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=1.401）；hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=1.451）；hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=1.487）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0024_591aa2be398e56d312eb（δ=+0, p24, d=1.256）；hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=1.615）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=1.615）
- place_burger_fries_0004_p0000_f87053bfab996e3e51cb：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=0.1803）；click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=0.3954）；hanging_mug_0000_p0000_7fa733a969426658e429（δ=-1, p0, d=0.4291）
- put_bottles_dustbin_0004_p0000_25213828dd0ab150e756：handover_block_0003_p0010_794c1ef45002ed3fbfb5（δ=+0, p10, d=1.461）；hanging_mug_0009_p0023_d4691604d885ec0e99a3（δ=+0, p23, d=1.65）；hanging_mug_0003_p0000_7e551ede2ca4ee2a8783（δ=+0, p0, d=1.862）
- stack_blocks_three_0009_p0000_b65253d0c45d4649dd35：place_burger_fries_0004_p0000_f87053bfab996e3e51cb（δ=+1, p0, d=0.8975）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=1.038）；hanging_mug_0000_p0000_7fa733a969426658e429（δ=-1, p0, d=1.167）

### world_action_heads

PCA3 解释方差 61.976%；聚类与三类结果的描述性 MI=0.196536 bits，与任务 MI=0.341361 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|14|{"1": 6, "0": 7, "-1": 1}|{"click_alarmclock": 2, "handover_block": 2, "hanging_mug": 7, "place_burger_fries": 1, "put_bottles_dustbin": 1, "stack_blocks_three": 1}|{"click_alarmclock/0": 1, "click_alarmclock/4": 1, "handover_block/3": 2, "hanging_mug/8": 1, "hanging_mug/9": 2, "place_burger_fries/4": 1, "put_bottles_dustbin/4": 1, "stack_blocks_three/9": 1, "hanging_mug/0": 2, "hanging_mug/3": 2}|[0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1]|
|1|18|{"0": 13, "1": 1, "-1": 4}|{"handover_block": 7, "hanging_mug": 11}|{"handover_block/3": 7, "hanging_mug/8": 1, "hanging_mug/9": 6, "hanging_mug/0": 2, "hanging_mug/3": 2}|[5, 10, 15, 21, 26, 31, 36, 6, 6, 11, 17, 7, 12, 18, 10, 20, 10, 21]|
|2|10|{"0": 8, "-1": 2}|{"hanging_mug": 10}|{"hanging_mug/9": 8, "hanging_mug/0": 1, "hanging_mug/3": 1}|[23, 29, 34, 40, 24, 30, 35, 41, 29, 32]|

救回状态的跨场景最近邻：

- click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=1.035）；stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=1.32）；hanging_mug_0003_p0000_7e551ede2ca4ee2a8783（δ=+0, p0, d=2.104）
- click_alarmclock_0004_p0000_8f89de3d9035540d6bed：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=1.035）；stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=1.512）；put_bottles_dustbin_0004_p0000_25213828dd0ab150e756（δ=+1, p0, d=2.09）
- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=3.199）；hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=3.543）；hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=3.544）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=1.871）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=4.695）；hanging_mug_0000_p0010_3980cc3ac26eb6255c3f（δ=-1, p10, d=5.831）
- place_burger_fries_0004_p0000_f87053bfab996e3e51cb：click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=2.33）；hanging_mug_0003_p0000_7e551ede2ca4ee2a8783（δ=+0, p0, d=2.488）；click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=2.496）
- put_bottles_dustbin_0004_p0000_25213828dd0ab150e756：stack_blocks_three_0009_p0000_b65253d0c45d4649dd35（δ=+1, p0, d=1.935）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=2.09）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=2.614）
- stack_blocks_three_0009_p0000_b65253d0c45d4649dd35：click_alarmclock_0000_p0000_5688e32fe30a4c49c5a6（δ=+1, p0, d=1.32）；click_alarmclock_0004_p0000_8f89de3d9035540d6bed（δ=+1, p0, d=1.512）；handover_block_0003_p0000_6390c29103bfd694a71f（δ=+0, p0, d=1.858）

### history_phase

PCA3 解释方差 100.000%；聚类与三类结果的描述性 MI=0.180628 bits，与任务 MI=0.107237 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|4|{"1": 1, "0": 3}|{"handover_block": 1, "hanging_mug": 3}|{"handover_block/3": 1, "hanging_mug/9": 1, "hanging_mug/0": 1, "hanging_mug/3": 1}|[1, 1, 1, 1]|
|1|7|{"0": 7}|{"hanging_mug": 7}|{"hanging_mug/9": 7}|[7, 12, 18, 24, 30, 35, 41]|
|2|21|{"0": 14, "1": 1, "-1": 6}|{"handover_block": 7, "hanging_mug": 14}|{"handover_block/3": 7, "hanging_mug/8": 1, "hanging_mug/9": 7, "hanging_mug/0": 3, "hanging_mug/3": 3}|[5, 10, 15, 21, 26, 31, 36, 6, 6, 11, 17, 23, 29, 34, 40, 10, 20, 29, 10, 21, 32]|

救回状态的跨场景最近邻：

- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=0）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=1.5）；hanging_mug_0009_p0012_815f097f10a900c646e4（δ=+0, p12, d=2.025）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=0）；handover_block_0003_p0005_e0124d318ee8b5b82865（δ=+0, p5, d=0.1667）；handover_block_0003_p0010_794c1ef45002ed3fbfb5（δ=+0, p10, d=0.4889）

### history_video

PCA3 解释方差 99.050%；聚类与三类结果的描述性 MI=0.145741 bits，与任务 MI=0.312089 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|11|{"0": 10, "-1": 1}|{"handover_block": 7, "hanging_mug": 4}|{"handover_block/3": 7, "hanging_mug/9": 3, "hanging_mug/3": 1}|[5, 10, 15, 21, 26, 31, 36, 6, 17, 18, 10]|
|1|18|{"1": 2, "0": 13, "-1": 3}|{"handover_block": 1, "hanging_mug": 17}|{"handover_block/3": 1, "hanging_mug/8": 1, "hanging_mug/9": 11, "hanging_mug/0": 3, "hanging_mug/3": 2}|[1, 6, 11, 29, 34, 40, 1, 7, 12, 24, 30, 35, 41, 1, 10, 29, 1, 32]|
|2|3|{"0": 1, "-1": 2}|{"hanging_mug": 3}|{"hanging_mug/9": 1, "hanging_mug/0": 1, "hanging_mug/3": 1}|[23, 20, 21]|

救回状态的跨场景最近邻：

- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=0.5893）；hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=0.7126）；hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=0.7758）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0041_2836bdca95ca5833381d（δ=+0, p41, d=0.803）；hanging_mug_0009_p0018_f2fd443c4e249bc52120（δ=+0, p18, d=1.077）；hanging_mug_0009_p0007_1d12006647f5c343a3c6（δ=+0, p7, d=1.225）

### history_world_action

PCA3 解释方差 89.677%；聚类与三类结果的描述性 MI=0.219666 bits，与任务 MI=0.241949 bits。

|簇|状态数|救回/不变/有害组成|任务组成|场景组成|plan indices|
|---|---:|---|---|---|---|
|0|11|{"0": 9, "1": 2}|{"handover_block": 3, "hanging_mug": 8}|{"handover_block/3": 3, "hanging_mug/8": 1, "hanging_mug/9": 5, "hanging_mug/0": 1, "hanging_mug/3": 1}|[5, 10, 1, 6, 6, 17, 1, 7, 18, 1, 1]|
|1|9|{"0": 7, "-1": 2}|{"handover_block": 5, "hanging_mug": 4}|{"handover_block/3": 5, "hanging_mug/9": 2, "hanging_mug/0": 1, "hanging_mug/3": 1}|[15, 21, 26, 31, 36, 11, 12, 10, 10]|
|2|12|{"0": 8, "-1": 4}|{"hanging_mug": 12}|{"hanging_mug/9": 8, "hanging_mug/0": 2, "hanging_mug/3": 2}|[23, 29, 34, 40, 24, 30, 35, 41, 20, 29, 21, 32]|

救回状态的跨场景最近邻：

- handover_block_0003_p0001_17e4c5a03b2322d9de46：hanging_mug_0000_p0001_235b1dd09152d8c5e546（δ=+0, p1, d=3.218）；hanging_mug_0003_p0001_5dc037064ef13edc8d15（δ=+0, p1, d=3.223）；hanging_mug_0009_p0001_0e9a955cd0226f148cfe（δ=+0, p1, d=4.997）
- hanging_mug_0008_p0006_2fcac02eeab0eb9e6beb：hanging_mug_0009_p0006_ec77de6b4baacb148dbf（δ=+0, p6, d=9.753）；handover_block_0003_p0010_794c1ef45002ed3fbfb5（δ=+0, p10, d=10.4）；handover_block_0003_p0001_17e4c5a03b2322d9de46（δ=+1, p1, d=10.75）

聚类相似不等于预算收益相似；任务、阶段、相机布局及场景也可形成簇。此处没有使用聚类标签训练选择器，没有新增 SR。
