# 从多视角高斯渲染到可编辑网格

这是独立的物体级实验。输入是分割后的多视角渲染、相机、深度和可选实拍照片。前端的相机估计、GS 训练和物体提取由已有项目负责。此处不修改主程序，也不必在主仓库中运行。单独一个高斯 PLY 缺少这里需要的相机与掩码。

[实验结果与局限](results/README.md) · [公开数据来源与许可](example/来源.md)

![熨斗实拍重建，上轮与本轮对照](results/iron.png)

## 快速运行

建议使用 Linux、NVIDIA GPU、匹配的 CUDA 编译工具链。主解释器需要 NumPy、SciPy、Pillow、trimesh、OpenCV、Open3D。拟合解释器在此基础上安装 CUDA PyTorch、ninja 和 nvdiffrast。自交检查解释器需要 pymeshlab。生成解释器按[腾讯官方仓库](https://github.com/Tencent-Hunyuan/Hunyuan3D-2)安装形状生成依赖、Pillow 和 trimesh。另备 [Hunyuan3D-2mv](https://huggingface.co/tencent/Hunyuan3D-2mv) 权重。传入包含 hunyuan3d-dit-v2-mv 子目录的路径。权重与上游代码须遵守各自许可。环境兼容时可以共用解释器。

实测组合为 Python 3.12、PyTorch 2.5.1+cu124、nvdiffrast 0.3.3、Open3D 0.20、trimesh 4.3.2、NumPy 2.1.3、PyMeshLab 2025.7.post1。并发使用的 GPU 报告为 RTX 4080 SUPER。建议单任务先预留数 GB 工作空间。显存峰值取决于分辨率和三角面数量。

解压后在此目录运行，按本机修改路径。样例已包含猫摆件的十二帧 2DGS 拟合输入。不会读取留出图或参考模型。

```sh
python validate.py example/lm_cat_gs
(cd generation && python -m unittest test_inputs)
python run.py --data example/lm_cat_gs --scale 1 --out trial \
  --source /path/to/Hunyuan3D-2 --weights /path/to/Hunyuan3D-2mv \
  --gen-python /path/to/gen/bin/python --gpu-python /path/to/fit/bin/python \
  --mesh-check-python /path/to/check/bin/python
```

打开 trial/result/color.glb 查看上色，mesh.glb 查看灰模。GLB 采用 Y 向上，原坐标网格是 mesh.ply。decision.json 给出选择、请求的生成分支和耗时。review.json 给出拟合指标和需要目检的风险。paint/observed.npz 记录直接取色与启发式可信度。检查背面、薄件、文字及遮挡。封闭和无自交仍不保证与实物一致。

## 三种运行方式

- direct 为默认模式。直接自动选多图并生成，进行姿态搜索、多尺度形变和局部精修。至少需要两个有效方向。无合格零自交候选时停止。可显式加 --allow-single 允许单图补救。
- upgrade 用于升级已有模型。传入 --previous 上轮最终 PLY 及 --original 对应初始 PLY，两者顶点索引与面连接应相同。均需原世界坐标。不提供时会先用固定四图重建上轮。只有拟合较差、拉伸、朝向或掩码触发时再生成。加 --allow-single 对应报告的按需策略。
- exhaustive 会比较上轮、自动多图、单图对照，包括各自的局部修正。报告主结果采用这一策略。要复现历史样本需传入当时的上轮和初始网格，并使用相同尺度、输入及权重。不同硬件和 CUDA 运算可能出现数值差异。实际使用偏好多图时优先 upgrade 或 direct。
- --geometry-only 跳过上色。--cache 指向已有 generation 目录，校验图像摘要和生成参数后复用，仅在同一权重版本下使用。--resume 继续原输出目录，须保持输入、代码、环境和模型不变。中断的上轮构建会另存后重跑。输出含指向输入的符号链接，搬运时保留原数据。
- 独立的追加实验 smooth.py 与 consensus.py 接受 --mesh、--fit、--scale、--out。这里 --fit 要给运行目录 inputs/物体名/clean.npz。仅输出几何，需用 texture/paint.py 重新上色。原始逐顶点位移容易损坏网格，两个脚本均会比较零位移，不自动进入正式输出。

## 自有物体输入

同一物体建立一个目录。世界 Z 向上，建议将最长边归一化到约 1，相机平移和深度同步换算。--scale 填参考长度。每帧应对准同一件物体。图像去畸变，内参与裁剪及缩放匹配。

- fit.npz 含 12 个不同拟合帧。names 为字符串，K 为 N×3×3，w2c 为 N×4×4 刚体世界到相机变换，使用 OpenCV 坐标，整数像素中心。mask 为 N×H×W 布尔，gs_alpha 为同尺寸 0–255，gs_depth 为相机 z 深度。rgb 和可选 gs_rgb 为 N×H×W×3 的 8 位 RGB。无效深度置零。尽量环绕并含俯视角。
- fit_rgba 下放同一顺序的 00.png 至 11.png。透明背景，物体保留 Alpha，视野一致，可用更高分辨率。
- photos.npz 用于实拍上色。names 为对应帧名，gt_0、gt_1 等按该文件的 names 顺序保存原分辨率 8 位 RGB。视野须与对应拟合帧一致。

样例来源为 Hinterstoisser 等的 LINEMOD（ACCV 2012），BOP 整理，按 CC BY 4.0 使用。已裁剪、归一化并用带深度监督的 2DGS 重建。相机和掩码依赖标注。具体来源及许可见 example/来源.md。数据准备与独立评测脚本见 benchmark 目录。未附私有场景、预训练权重或完整原始数据。

## 成品导出

有颜色时还输出 clean_color.glb 和 export.json。只从索引表中移除同一面重复使用同一顶点的三角形。逐字节核对原顶点属性，保留材质、可见几何和孔洞。网格检查区分开口边、非流形边和封闭性。可独立执行 `python export_mesh.py color.glb clean.glb`。仍须检查自交、孤立碎片、法向和实物尺寸。

## 可选的深度优先实验

若有可信多视角深度，可在已选的多图网格上运行下列追加步骤。它提高深度项权重，用 12、24、40 级控制网格修正。拟合视角的深度必须不退步，IoU 和边界 F1 的下降各不得超过 0.4、1.2 个百分点，自交面不得增多。未通过就沿用输入。该策略仍可能在留出视角或真实三维上退步。

```sh
export MESH_CHECK_PY=/path/to/check/bin/python
F=trial/inputs/lm_cat_gs/clean.npz
python depth_refine.py --mesh trial/result/mesh.ply --fit "$F" --scale 1 \
  --out depth_trial --gpu-python /path/to/fit/bin/python
python texture/paint.py --mesh depth_trial/mesh.ply --fit "$F" \
  --photos example/lm_cat_gs/photos.npz --out depth_trial/paint
python export_mesh.py depth_trial/paint/refinedcolor.glb depth_trial/clean.glb
```

若有孤立黑斑，可在删除退化面之前，用 texture/despeckle.py 对同一网格的原始上色单独试修。用法及局限见 texture/SPOTS.md。该步骤不默认开启。
