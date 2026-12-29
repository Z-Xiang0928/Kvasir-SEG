# Kvasir-SEG 结直肠息肉分割

本项目用 PyTorch 实现 U-Net 和 ResNet34-UNet，通过五组实验比较编码器、CBAM 注意力模块和损失函数对息肉分割的影响。仓库包含 [实验配置](configs/)、[训练权重](weights/) 和 [预测掩码](predictions/)。

**主模型 [Exp4](configs/exp4_resnet34_cbam_hybrid.yaml)** 在 100 张测试图像上取得最高的 Dice（92.04%）和 IoU（86.88%）。Exp5 的召回率最高（94.76%），Exp2 的特异度最高（98.41%）。

## 五组消融实验

按种子 42 将 1,000 张图像划分为训练集 800 张、验证集 100 张和测试集 100 张。每组训练 300 轮，选取验证集 Dice 最高的权重进行测试。混合损失为 **0.5 × BCE + 0.5 × Soft Dice Loss**。

下表为正式测试结果（%），加粗表示该列最高值。评估使用 384 × 384 图像，前景概率阈值为 0.5，关闭测试时增强（TTA）。各项指标先逐图计算，再取 100 张图像的平均值。

| 实验 | 模型 | CBAM | 损失 | Dice ↑ | IoU ↑ | 精确率 ↑ | 召回率 ↑ | 特异度 ↑ |
|:---|:---|:---:|:---|---:|---:|---:|---:|---:|
| Exp1 | U-Net | 无 | BCE | 87.24 | 79.97 | 88.69 | 89.52 | 98.08 |
| Exp2 | ResNet34-UNet | 无 | BCE | 91.78 | 86.41 | 91.84 | 93.67 | **98.41** |
| Exp3 | ResNet34-UNet | 有 | BCE | 90.93 | 85.23 | 91.63 | 93.14 | 98.36 |
| Exp4 | ResNet34-UNet | 有 | 混合 | **92.04** | **86.88** | **92.06** | 94.43 | 98.30 |
| Exp5 | ResNet34-UNet | 无 | 混合 | 90.76 | 84.87 | 89.20 | **94.76** | 97.74 |

### CBAM 和混合损失分别带来了什么变化？

- **固定混合损失，加入 CBAM（Exp5 → Exp4）** 后，Dice 提高 1.28 个百分点，精确率提高 2.86 个百分点，召回率下降 0.32 个百分点。使用 BCE 时（Exp2 → Exp3），加入 CBAM 后 Dice 下降 0.84 个百分点。
- **固定 CBAM，改用混合损失（Exp3 → Exp4）** 后，Dice 提高 1.10 个百分点。去掉 CBAM 后做同样的替换（Exp2 → Exp5），召回率提高 1.09 个百分点，Dice 下降 1.02 个百分点。

两项改动搭配使用时表现最好。Exp4 比 Exp2 的 Dice 高 0.26 个百分点，IoU 高 0.47 个百分点。以上差值按未四舍五入的指标计算，仅反映这次固定划分和单个随机种子的结果。

## 分割效果对比

每行是一张测试样例，从左到右依次为原图、人工标注和 Exp1 至 Exp5 的预测。白色表示息肉区域。点击图片可查看各模型的单图 Dice。

[![六张内镜图像的人工标注与五组模型预测掩码逐行对比](predictions/comparison.png)](predictions/comparison.png)

第三行中，Exp1 只覆盖了部分标注区域（Dice 0.397），其余四组均达到 0.972 以上。第四行中，Exp1 得分最高（0.969）。这六张样例展示了不同图像上的预测差异。

> 图中分数由 `compare.py` 使用 CPU FP32 在原图尺寸上计算。上表汇总完整测试集在统一尺寸下的结果。

## 安装与准备

建议使用 Python 3.12。权重由 Git LFS 管理，请先安装 [Git LFS](https://git-lfs.com/)，再运行以下命令。

```bash
git lfs install
git clone https://github.com/Z-Xiang0928/Kvasir-SEG.git
cd Kvasir-SEG
git lfs pull
python -m pip install -r requirements.txt
python -m pytest -q
```

已附数据、划分、示例和 ResNet34 初始化权重。无需重复下载。训练默认使用 384×384、batch 16、300 轮。CPU 使用 FP32，GPU 训练默认要求原生 BF16。

## 复现对比图与测试指标

五组最佳模型均在 weights/对应配置名/best.pt。根目录下运行以下命令即可生成 6 张示例图的五组预测与 outputs/comparison_随机编号/comparison.png，无需训练。

```bash
python compare.py
```

|配置名|最佳轮次|
|---|---:|
|exp1_unet_bce|186|
|exp2_resnet34_bce|203|
|exp3_resnet34_cbam_bce|153|
|exp4_resnet34_cbam_hybrid|142|
|exp5_resnet34_hybrid|69|

将下方路径中的配置名替换为表中任意一项，即可评估对应模型。以下以 Exp4 为例。推理自定义图片时可省略 --mask-dir。不支持原生 BF16 时推理自动改用 FP32，旧显卡默认评估批量最多为 2。可用 --batch-size 1 降低显存占用。eval.py 写入 outputs/evaluation/ 下的新目录，compare.py 和 eval.py 均可用 --output 指定尚不存在的目录。infer.py 重复使用同一输出目录会更新同名结果，请注意区分。

```bash
python infer.py --checkpoint weights/exp4_resnet34_cbam_hybrid/best.pt --input demo_samples/images --mask-dir demo_samples/masks --output outputs/demo_vis
python eval.py --checkpoint weights/exp4_resnet34_cbam_hybrid/best.pt
```

## 重新训练（可选）

```bash
python train.py --config configs/exp4_resnet34_cbam_hybrid.yaml
python scripts/run_ablation.py --output runs
```

第一条训练单组，第二条独立训练五组。新训练输出与 weights/ 分开保存。各组 best.pt 取验证 Dice 最高轮次，last.pt 用于续训，本包只附最佳权重和 ResNet34 初始化权重。


## 兼容性与核对

- 环境建议使用独立 Python 3.12，确认 PyTorch 与 torchvision 构建匹配。若要用 GPU，请确保当前 PyTorch 支持相应 CUDA 设备。
- 不支持原生 BF16 的显卡可给训练命令加 `--amp fp32 --batch-size 2`。此设置与原 300 轮的数值条件不同，续训时必须沿用同一设置。
- 五组小规模流程检查可用 `python scripts/run_ablation.py --mini --output scratch`。只跑 2 轮，每个划分取 6 张，结果仅用于调试。
- 测试指标在 384×384 下以概率 ≥0.5 判前景，逐图宏平均。分母为零时分数按 1 处理，空预测时应同时检查 Recall 和 empty_predictions。演示图在原尺寸评估，不可替代完整测试。
- 训练集在线增强、验证和测试集固定缩放与归一化。数据文件名列表必须互斥。配置、权重与最佳轮次由测试验证。使用 `python scripts/summarize.py --root runs --check` 校验完整训练记录。
