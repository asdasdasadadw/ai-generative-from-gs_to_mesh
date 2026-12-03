# 可选的局部暗斑修复

`despeckle.py` 可单独复制。用 Python 3 安装 numpy、scipy、trimesh、open3d。只处理已上色的物体，保留原材质、透明度、拓扑和顶点顺序。原 observed.npz 仍描述修复前的观测情况，修补颜色来自邻域插值，不能计为新增观测。

```sh
python despeckle.py --mesh mesh.ply --src paint/refinedcolor.glb \
    --fit clean/fit.npz --out repaired
```

- mesh.ply 使用相机所在的项目坐标系。GLB 需要与其逐顶点逐三角面对应，坐标按 (x,z,-y) 导出，单个图元的 COLOR_0 为归一化无符号 8 位 RGBA。脚本写出 repaired/refinedcolor.glb 和 stats.json，逐字节核验除 RGB 外的内容。请选择新的输出目录。
- fit.npz 只需已配准的拟合帧 K[N,3,3]、w2c[N,4,4]、mask[N,H,W]、rgb[N,H,W,3]。使用 OpenCV 相机坐标，掩码非零为前景，RGB 是 0 到 255 的 sRGB。请使用干净的前景掩码。
- 先在三角网格邻接图做 9 步亮度闭运算，以差值超过 13 的连通块为候选，要求峰值至少 25。跳过过大、细长、周围颜色复杂、靠近强对比细节的块。尺寸上限是包围盒最长边的 4.5% 和 480 个顶点。固定跳数对不同网格密度的表现可能不同。
- 对候选中心做射线可见性检查。至少一个可见拟合视角的局部照片应缺少对应暗斑。任一合格视角支持暗斑就跳过。最后以边界颜色作调和插值，保留 6% 原色。投影错位、照片分辨率有限或细小文字仍可能导致误改。长条边缘漏色、大片缺色、表面凹凸和网格孔洞不在修复范围内。

## 批量复核

spots.sha256 固定了修复和评估脚本。规则制定参考猫、灯、警示牌的拟合图。部分病例已用于更早的上色实验，本次仅在规则固定后比较修复前后的留出帧。相同物体的代理版和 2DGS 版有相关性。

已具备原实验目录时可运行 `python spot_worker.py`。它还需本目录的 paths.py、spot_compare.py、render.py、baseline.py 和 OpenCV。等待每组 alternatives 中的 audit.json 和 texture/final 中的 ready，有 alternatives 网格则优先使用该网格与配套上色，否则读取 selected 网格与 final 上色。输入 GLB 必须与网格吻合。输出在 spots/<物体> 下。批量评估需要 eval.npz 中的 names、K、w2c、mask、rgb 和拟合帧 names。独立修复无需留出数据。

- comparison.jpg 上排为全物体，下排放大拟合视角中变化最集中的区域。四列依次为修复前、修复后、橙色标记变化超过 1 的像素、拟合照片。control 图另展示固定视角。可视化使用无额外光照的顶点色。局部特写用于检查修改内容，不能代表平均效果。
- stats.json 记录源文件、规则和输出哈希、候选筛除原因及各修补区域。color_eval.json 逐帧记录同一网格可见前景上的颜色和梯度误差。梯度取水平、垂直相邻点的有符号 RGB 差，两端均须可见。数值单位为 0 到 255 的 sRGB。各非空帧等权。affected 只统计任一通道变化超过 0.0001 的像素或接触这些像素的边。
- 在本地同步源文件与结果后运行 `python spot_summary.py 17` 校验并更新 spot_summary.csv。delta 为修复后减修复前，负值改善。affected 的有效样本很少，应同时看 eval_changed 和整体指标。某组没有可见变化时 affected 为空。
表中 pooled 后缀另按实际变化像素数或边数加权。某些视角只有一两个像素发生变化，按帧等权和按像素加权的结果可能方向相反。
