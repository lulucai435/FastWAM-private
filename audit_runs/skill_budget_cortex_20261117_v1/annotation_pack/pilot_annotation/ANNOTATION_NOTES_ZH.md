# 匿名图像阶段试标说明

本文件为模型基于可见图像作出的独立试标，不是人工 GT。输入仅使用 visible 目录内的 case 元数据和图像；未读取隐藏结果或任何结果映射，也未推测未来结局。仅使用 CPU/PIL 整理联系图，没有使用 GPU 或外部模型 API。

已实际调用 view_image 查看 contact_01.png 至 contact_14.png：每页 3 个 case，按过去两帧、过去一帧、当前排列；覆盖 K001–K042 全部 42 个 case、102 张可用原始图像，每张包含三相机画面。K001/current.png 另直接查看过一次。联系图仅作 1.5 倍显示缩放，没有增加源图细节。

skill 与 phase 是当前可见活动判断；任务文字只帮助辨识物体，不用于硬推阶段。activities 支持并行活动；K011 记录了左臂撤离与右臂接近。alternatives 保留候选，不等同于确证。holding_observed、support_observed 取 yes/no/unknown；yes 仅代表视觉上可见的持有/支撑关系，不证明抓持牢固或承重稳定。confidence 为主观判断分数，未经校准。left/right 按画面进入方向与腕视图对应识别；无活动证据时写 unknown。

单帧远离物体的 case 保留 unknown。接触遮挡、仅有携物搬运但不能区分 Pick/Place、挂架接触不清等情况均保留歧义。并非所有技能和阶段都能在本包中得到可确认的例子。未使用任务序号或相对帧索引推断技能进度。

## 实际查看的原始图像清单

以下图像均在上述联系图中经 view_image 逐页查看；路径相对 visible。

- K001: K001/past_2.png, K001/past_1.png, K001/current.png
- K002: K002/current.png
- K003: K003/past_2.png, K003/past_1.png, K003/current.png
- K004: K004/past_1.png, K004/current.png
- K005: K005/past_2.png, K005/past_1.png, K005/current.png
- K006: K006/current.png
- K007: K007/past_1.png, K007/current.png
- K008: K008/current.png
- K009: K009/past_2.png, K009/past_1.png, K009/current.png
- K010: K010/past_2.png, K010/past_1.png, K010/current.png
- K011: K011/past_2.png, K011/past_1.png, K011/current.png
- K012: K012/past_2.png, K012/past_1.png, K012/current.png
- K013: K013/past_2.png, K013/past_1.png, K013/current.png
- K014: K014/past_2.png, K014/past_1.png, K014/current.png
- K015: K015/past_2.png, K015/past_1.png, K015/current.png
- K016: K016/past_2.png, K016/past_1.png, K016/current.png
- K017: K017/past_2.png, K017/past_1.png, K017/current.png
- K018: K018/current.png
- K019: K019/past_2.png, K019/past_1.png, K019/current.png
- K020: K020/current.png
- K021: K021/past_2.png, K021/past_1.png, K021/current.png
- K022: K022/past_2.png, K022/past_1.png, K022/current.png
- K023: K023/past_1.png, K023/current.png
- K024: K024/current.png
- K025: K025/past_2.png, K025/past_1.png, K025/current.png
- K026: K026/past_1.png, K026/current.png
- K027: K027/past_2.png, K027/past_1.png, K027/current.png
- K028: K028/past_2.png, K028/past_1.png, K028/current.png
- K029: K029/past_2.png, K029/past_1.png, K029/current.png
- K030: K030/past_2.png, K030/past_1.png, K030/current.png
- K031: K031/past_2.png, K031/past_1.png, K031/current.png
- K032: K032/past_2.png, K032/past_1.png, K032/current.png
- K033: K033/past_2.png, K033/past_1.png, K033/current.png
- K034: K034/past_2.png, K034/past_1.png, K034/current.png
- K035: K035/past_2.png, K035/past_1.png, K035/current.png
- K036: K036/current.png
- K037: K037/past_2.png, K037/past_1.png, K037/current.png
- K038: K038/current.png
- K039: K039/current.png
- K040: K040/current.png
- K041: K041/past_2.png, K041/past_1.png, K041/current.png
- K042: K042/past_2.png, K042/past_1.png, K042/current.png
