# 生成前自动选图与粗对齐

该目录只读拟合相机与透明背景图。它不访问留出帧。输出是一份已粗对齐的完整生成网格和一份同坐标的简化网格，后续仍需用形变与独立评价模块。

## 输入

把同一物体的数据放到一个以物体名命名的目录，如 data/toy。世界坐标 Z 向上，先把物体最长边归一化到约 1，同时转换相机平移和深度。fit.npz 包含独立字符串帧名 names、OpenCV 相机 K[N,3,3] 和 w2c[N,4,4]、mask[N,H,W]、gs_depth 相机 z 深度、gs_alpha 透明度（0–255），以及 gs_rgb 或 rgb（0–255 RGB）。每帧应含有效前景深度。fit_rgba/00.png、01.png 等为同视野、同顺序的 RGBA 参考图，可用更高分辨率。RGB-D 转移试验以观测照片代替 GS 图，应单列。

## 环境和命令

预处理使用 Python 3.10+、NumPy、SciPy、Pillow 和 OpenCV。生成使用官方腾讯 Hunyuan3D-2 及其依赖、trimesh、CUDA 和 Hunyuan3D-2mv 权重。对齐解释器需支持 CUDA PyTorch、nvdiffrast、Open3D、OpenCV、trimesh、NumPy 和 SciPy。先确认本地有权使用权重和相应数据。

```sh
python inputs.py data/toy work/toy --fixed
python generate.py --out work --source /path/to/Hunyuan3D-2 \
  --weights /path/to/Hunyuan3D-2mv --align-python /path/to/align/python \
  --modes auto --data data/toy
```

work/toy/plan.json 保存选择理由。若 retry_single 为真，可在需要重试时用 --modes single 再调用生成脚本。省略 --modes 会运行计划中列出的全部候选，便于消融。输入准备时可选 --single 强制预留单图，--fixed 添加旧四图基线。请对改变过的输入使用新目录。输出目录名须与 data/toy 的末级目录名一致。

## 决策

1. 将拟合帧有效深度反投影到其他相机。根据落在其他前景掩码中的比例和深度相符程度估计可靠性。跨视角冲突明显时，过滤低支持区域、狭长连接和次要分量。细带等真实结构也可能被误删，须复核输入图。
2. 在有效深度点上估计主轴。对明显平躺、长轴突出、主要从同一侧拍摄的物体，将主轴较密集的一端朝上，并用可见侧法线作为正面。其他物体使用世界竖直方向。这里的“正面”是几何参考，不保证有脸或文字。
3. 综合视角误差、前景面积、清晰度、紧凑度、可靠性与出画情况，给前、左、后、右分配不同相机。常规角度误差上限 54°，旋正时 62°，所选方向两两至少间隔 32°。不满足条件就省略该方向。计划不会用翻转图冒充背面。
4. 当覆盖不足、方向偏斜、横卧或掩码冲突时，可比较单图。掩码冲突时该单图取最高图像质量的帧，其他情况下使用正面。旧四图基线沿用原角度间隔规则。无法构成一圈时改为四个最接近的不同方向，plan.json 会注明 legacy_ring_nearest_four。
5. 用相同的四视角权重做一次联合推理，30 步、引导强度 5、种子 1234、八叉树分辨率 320。按 72 个离散候选初始化，用拟合轮廓与深度优化相似变换，保留完整面及五万面代理。初始对齐的近远裁剪范围约 0.001 到 100。
6. 若传入 --cache 历史目录，可复用同标签同 PNG 哈希、相同模型名及采样参数的原始网格。只有拟合归档哈希也相同才复用对齐。请仅提供自己确认过的同一权重版本、实现及设置的可信目录，缓存不校验权重文件内容。缓存命中时 inference_s 和 alignment_s 保留历史时间，actual_inference_s 和 actual_alignment_s 记录本次新增时间。共享模型首次加载另见 generation.json，不能把单样例推理时间直接等同于端到端耗时。

## 输出

每个候选在 work/toy/auto、single 或 fixed 下。ready 表示写入完成。full.ply 和 proxy.ply 同坐标。info.json 记录成本、视图和粗对齐拟合 IoU，pose.json 记录位姿。views/overview.jpg 展示实际输入。仅使用 plan.json 对应的视图名。粗对齐分数不能代替留出评价。

若已有计划没有单图分支，可额外运行 python extra.py work/toy。该命令保留原计划，复制同一张正面图到 single/views，另写 extra_plan.json。随后在 generate.py 命令中加入 --plan-name extra_plan.json --modes single。该分支是消融，不应计为默认策略实际调用。

### 一条命令重做

在预处理环境执行下面的命令。省略最后两个开关时，只生成 auto 和预检触发的 single。若需要先看 auto 下游结果，再决定是否运行 single，可加 --only auto，第二次以 --resume --only single 运行。--all-singles 会保留未触发的额外单图作为单列对照。

```sh
python pipeline.py --data data/toy --out work \
  --source /path/to/Hunyuan3D-2 --weights /path/to/Hunyuan3D-2mv \
  --gen-python /path/to/generation/python --align-python /path/to/align/python \
  --fixed --all-singles
python audit.py work --complete
```

该入口到初始网格为止，后续另调用形变、筛选与上色程序。输出 audit.csv 只描述生成与初对齐成本，不包含形变、上色、独立评估或模型共享加载时间。

## 快速自检及输入规模

在预处理环境运行 `python -m unittest test_inputs`。六项 CPU 检查覆盖四方向顺序、近重复相机、低支持视图、回退、滚转与额外单图计划隔离，以及单侧拍摄时旧基线的替代规则。测试用程序生成的球体，不需要生成权重。

建议从已有拟合帧中提供约 8–16 张有有效前景深度、视角分散的参考图。当前清理步骤逐对投影，旧基线还枚举四帧排列。不要直接把几百帧视频全传给这个入口，尤其是启用 --fixed 时。固定基线至少要四张图。自动分支若只有一个可用方向就退到单张，无法凭此验证背面。实际任务还需要足够的拟合视角来对齐。
