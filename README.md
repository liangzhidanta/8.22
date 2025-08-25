# ViT 低秩分解验证与特征可视化

本项目的 `vit_low_rank_experiment.ipynb` 实验包含：
- 将任意输入图像缩放为 224×224×3，送入 `vit_base_patch16_224`；
- 逐阶段提取并可视化特征（`patch_embed`、各 Transformer Block 输出、`norm`），打印中文尺寸；
- 对代表性阶段的 token 特征做 SVD 低秩重建并给出相对 Frobenius 误差。

## ViT 各阶段特征含义
- 补丁嵌入（patch_embed）:
  - 将 224×224 图像按 16×16 切成 14×14=196 个补丁（tokens）。
  - 每个 token 为 C 维（`vit_base` 的 C=768）。因此张量形状为 `[B, N, C] = [1, 196, 768]`。
  - 可视化时，我们把 `[N, C]` 看作 `H×W×C`（H=W=14），将 token 重排成网格并按通道显示若干幅热图。
- Transformer Block 输出：
  - 每个 Block 的输出是 `[B, 1+N, C]`，其中首位为 CLS token。可视化时通常去掉 CLS，仅展示图像相关的 N 个 token。
- 最终层归一化（norm）：
  - 最后一个 Block 后的规范化输出，用于分类头之前的表示。

## “展示 8 个 channel” 的含义
- ViT 并不会把图像“变成 8 个通道”。`vit_base` 的通道维 C=768。
- Notebook 中的可视化参数 `max_channels=8` 表示“从 C=768 个通道中挑选前 8 个通道进行展示”。
- 你可以在 Notebook 中调大 `max_channels` 以查看更多通道（会增加子图数量）。

## SVD 低秩重建的含义
- 针对某一阶段的 token 特征 `X ∈ R^{N×C}`（N=196，C=768），进行奇异值分解：`X = U Σ V^T`。
- 取秩 r 的近似：`X_r = U_r Σ_r V_r^T`，称为“低秩重建”。
- 直观含义：用 r 个主成分近似原始特征，r 越大，可表达的细节越多。

## 指标 rel_F_error 的定义与解读
- 定义：`rel_F_error = ||X − X_r||_F / ||X||_F`（Frobenius 范数的相对误差）。
- 取值范围：[0, 1]（通常）。越小越好：
  - 0 表示重建与原始完全一致；
  - 随着 r 增大，误差应下降（信息保留更多）。

---

## 问答：关于本实验的三个具体问题
1. 低秩分解时，我们把特征视为 `196×768` 的矩阵还是 `768` 个 `14×14`？
   - 采用前者：把 tokens 沿空间展开得到 `N=196`，与通道 `C=768` 组成 `X ∈ R^{N×C}`，对 `X` 做一次 SVD；并非对每个 `14×14` 通道单独做 SVD。
2. 分解出来的矩阵尺寸是多少？与原特征图的比较？
   - 原始矩阵：`X` 的形状为 `[N, C] = [196, 768]`。
   - 完整分解：`U ∈ R^{196×196}`, `Σ ∈ R^{196}`, `V^T ∈ R^{196×768}`（`full_matrices=False` 时）。
   - 秩 r 近似：`U_r ∈ R^{196×r}`, `Σ_r ∈ R^{r}`, `V_r^T ∈ R^{r×768}`；重建 `X_r ∈ R^{196×768}`，与原 `X` 形状一致。
   - Notebook 会在每个阶段打印这些形状，方便对比。
3. `rel_F_error` 的可视化
   - Notebook 已绘制 `rel_F_error` 随 `rank` 的折线图；曲线越低代表重建越接近原始（更好）。

## 如何调整可视化
- 在函数 `show_feature_maps(..., max_channels=8)` 中可调整 `max_channels` 以控制显示通道数。
- 若标题有重叠，可调 `figsize` 或 `fontsize`，或改变每行子图数 `cols`。

## 运行方式
- 直接打开并逐单元运行 Notebook，或使用无头执行：
```
MPLBACKEND=Agg conda run -n qwen jupyter nbconvert --to notebook --inplace --execute /Users/apple/code/8.22/vit_low_rank_experiment.ipynb --ExecutePreprocessor.timeout=1200
```

## 低秩传输与噪声仿真（LoRA 风格）
- 将 `X` 的秩 `r` 近似 `L=U_r Σ_r V_r^T` 拆为两小矩阵 `A=U_r Σ_r^{1/2} ∈ R^{N×r}`、`B=Σ_r^{1/2} V_r^T ∈ R^{r×C}`，在信道分别传输 `A` 与 `B`。
- 信道添加 AWGN：得到 `A'`、`B'`，在接收端重构 `L' = A' B'`。
- 指标：`rel_F_error(L,L') = ||L−L'||_F / ||L||_F`，越小越好。
- Notebook 中提供两类曲线：
  - 固定 rank，误差随 `SNR(dB)` 变化的折线图；
  - 固定 SNR，误差随 `rank` 变化的折线图。

### 实验观察（示例）
- SNR 提升会显著降低重构误差；
- 在相同 SNR 下，增大 `rank` 可降低误差，但信息量与传输代价也随之增大；
- 在中高 SNR（如 20–40 dB）且较小 rank（如 16–32）时，可获得较低的 `rel_F_error`，说明特征确有低秩可压缩性。

> 你可在 Notebook 末尾的“低秩传输与噪声仿真”单元调整 `ranks_lr` 与 `snr_db_list` 进一步探索。
