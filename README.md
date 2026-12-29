# Kvasir-SEG 二值分割

使用 PyTorch 实现 U-Net、ResNet34 编解码网络、CBAM 和 BCE / Soft Dice 损失。建议 Python 3.12。以下命令均在项目根目录运行。

## 安装与准备

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

已附数据、划分、示例和 ResNet34 初始化权重。无需重复下载。数据按种子 42 划分为 800/100/100。训练默认使用 384×384、batch 16、300 轮。CPU 使用 FP32，GPU 训练默认要求原生 BF16。

## 直接推理

五组最佳模型均在 weights/对应配置名/best.pt。根目录下运行以下命令即可生成 6 张示例图的五组预测与 outputs/comparison_随机编号/comparison.png，无需训练。

```bash
python compare.py
```

对比图从左至右为原图、真值、Exp1 至 Exp5。compare.py 使用 CPU FP32，在原图尺寸阈值化后计算示例 Dice。figures/ 中的历史图片与此次输出可能略有差异。示例图的分数不能代替完整测试集结果。

|配置名|最佳轮次|
|---|---:|
|exp1_unet_bce|186|
|exp2_resnet34_bce|203|
|exp3_resnet34_cbam_bce|153|
|exp4_resnet34_cbam_hybrid|142|
|exp5_resnet34_hybrid|69|

单独使用 Exp4 进行推理或评估。推理自定义图片时可省略 --mask-dir。不支持原生 BF16 时推理自动改用 FP32，旧显卡默认评估批量最多为 2。可用 --batch-size 1 降低显存占用。eval.py 写入 outputs/evaluation/ 下的新目录，compare.py 和 eval.py 均可用 --output 指定尚不存在的目录。infer.py 重复使用同一输出目录会更新同名结果，请注意区分。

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
