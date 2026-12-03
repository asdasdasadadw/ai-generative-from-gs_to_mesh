# 多视角形变与上色

输入为已初步对齐的生成网格和多相机观测。此工具独立运行。四图生成、相机估计、分割、初始坐标对齐及补拓扑需另行处理。

### 环境

建议 Linux、Python 3.11 或 3.12、NVIDIA GPU。几何评估环境需要 numpy、scipy、trimesh、opencv-python-headless、open3d、Pillow。拟合环境需装 numpy、scipy、trimesh、opencv-python-headless、CUDA 版 PyTorch、ninja 和 nvdiffrast，并配置匹配的 CUDA 编译工具链。自交检测需要 pymeshlab。三个环境可合并，也可分别传入解释器路径。

### 示例

```sh
python run.py --mesh full.ply --proxy proxy.ply --fit fit.npz \
  --scale 0.95 --photos frames_median.npz --out new_result \
  --gpu-python /path/to/gpu/python --mesh-check-python /path/to/mesh/python
```

输出目录须为新路径。省略两个解释器参数时使用当前 Python。建议准备数 GB 临时空间。省略 --photos 可只跑几何。已有旧版形变结果可用 --baseline refined.ply 节省一次拟合，三角面索引和顺序必须与 full.ply 相同。

- full.ply 为完整三角网格。proxy.ply 为简化到约五万面的同坐标网格。使用与相机一致的世界坐标，Z 向上。建议归一化物体最长边到 1 附近，并同步调整相机平移和深度。scale 是物体参考长度，需按样例调整。
- fit.npz 包含 names[N] 唯一字符串、K[N,3,3]、w2c[N,4,4]、mask[N,H,W] 布尔、gs_alpha[N,H,W] 0–255、gs_depth[N,H,W] 相机 z 深度。相机采用 OpenCV 坐标，像素中心为整数。至少六帧，实验用十二帧。排除空掩码和无有效深度的帧。只输入拟合帧。
- 上色还需要 fit.npz 中的 rgb[N,H,W,3] 和单独的 frames_median.npz。后者含 names 及按对应顺序编号的 gt_0、gt_1 等原分辨率 RGB 照片，值域为 0–255。图像视野应匹配。
- mesh.ply 保留原坐标，mesh.glb 和 paint/refinedcolor.glb 转为 Y 向上。颜色写入顶点。decision.json 保存选择依据，review.json 给出待检查项。阈值是经验提示，不能证明几何准确。
- 流程先检查跨视角深度一致性，再搜索多种初始朝向，比较原姿态形变、重新对齐形变、加入表面点约束的形变和旧版。后两种新对齐候选与原姿态候选中，拟合得分最高的两组另留三帧做形变稳定性检查。对齐和清理已看过这些帧。自交面数超过旧版的候选被排除。最终外部评价必须另留视角。
- 新版保留输入网格的面连接。严重错生、遮挡、分割换目标、形状压扁都可能需要人工复核。贴色会延拓未观测区域。此工具不附带训练权重或原始素材。

### 上游视角检查（独立探索）

若原始物体细长、平躺且相机集中在一侧，可在生成前运行以下命令。

```sh
python check_views.py --fit fit.npz --rgba fit_rgba --out views
```

fit_rgba 按拟合顺序存放 00.png、01.png 等透明背景 GS 渲染。views.json 给出相对于主轴估计坐标系的最近相机角度偏差。满足探索条件时另导出旋正的正面和两个侧向候选。检查方向后可以用正面单图重新生成，再将新网格对齐后交给 run.py。导出的左右图可能都偏正面。程序不会虚构背面。密集端朝上的假设可能不适合其他类别，当前只在米色玩偶上验证过重生成效果。该步骤不参与固定输入的八件对比。

### 输出复核和薄平面备选

运行通用版后，可用下列命令检查低可靠度分割、单侧拍摄和薄平面。这些启发式建议来自开发样例，不会修改主结果。

```sh
python preflight.py --raw-fit fit.npz --clean-fit new_result/core/clean/object/fit.npz --out suggestions.json
python planar.py --fit fit.npz --photos frames_median.npz --originals images --out flat_result
```

仅当目标确实是平整的矩形区域且需要保留印刷细节时，才使用第二条命令。可选的 images 目录存放以帧名命名的原始 JPG。省略时使用照片归档分辨率。若方向倒置可加 --flip。输出 flat.glb 是单面纹理片，只有两个三角面，不能代替有厚度和背面的物体。拟合不满足平面、矩形或覆盖条件时脚本会停止。
