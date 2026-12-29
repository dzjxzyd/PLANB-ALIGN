# 方案 B 操作方案：两个编码器对齐

版本 v3，2026-12-28。必须和 `peptide-lm-v3-eval.md`（PepBenchmark 评测规范）一起读，所有评测细节以那份为准。另一个 agent 在独立实现方案 A（单编码器、多种写法），两边互不依赖，只共用评测规范和结果文件格式。

本文档里标“已核实”或“实测”的内容，是我在 2026-12-28 对照仓库代码、数据文件或在 CPU 上跑过的；标“假设”的没有实测。硬件是一张租来的 L40S（48 GB）。

## 1. 要做的东西

用两个现成的编码器：

- 序列编码器：PepBERT-large，输入字母序列。
- SMILES 编码器：PeptideCLM-2，输入整个分子的 SMILES。

拿天然肽的“序列和它的 SMILES”成对数据做对比学习，把两个编码器的输出对到同一个向量空间。对齐以后，天然肽可以从任何一边输入，修饰肽从 SMILES 一边输入。

要回答的三个问题：

- Q1 对齐能不能把序列模型学到的东西传给 SMILES 编码器，使 SMILES 输入在天然肽任务上接近序列模型。论文里 SMILES 模型在 22 个天然分类数据集上平均 62 到 73，序列模型约 80。
- Q2 只用天然肽做对齐，SMILES 编码器处理修饰肽的能力是变好、不变还是变差。
- Q3 两个编码器的向量能不能互换使用，也就是在一边训练的预测头放到另一边还管不管用。

最终结果只在 PepBenchmark 上报告。第 8 节的内部诊断只用来做中途决策和解释结果。

## 2. 资源清单（已核实）

| 资源 | 位置 | 核实到的内容 |
|---|---|---|
| 序列编码器代码 | GitHub `dzjxzyd/PepBERT-large`（commit `9a64450`） | `model.py`、`config.py`、`tokenizer.json` |
| 序列编码器权重 | Hugging Face model `dzjxzyd/PepBERT-large-UniParc`，文件 `tmodel_17.pt`，取 `state["model_state_dict"]` | 6 层、8 头、320 维、`d_ff` 640，494 万参数；词表 29；输入加 `[SOS]`、`[EOS]`；README 的取向量方式是去掉首尾后对 residue 取平均 |
| SMILES 编码器 | Hugging Face model `aaronfeller/peptideclm-2-mlm-small`（MIT 许可） | 512 维、14 层、8 头、前馈 768、词表 405、RoPE、SwiGLU、dropout 0.1；模型最长 2,048 个 token；`model.safetensors` 126.7 MB，约 3,200 万参数 |
| SMILES 编码器代码 | GitHub `AaronFeller/PeptideCLM-2`（commit `6b9708d`） | 预训练脚本 `training/00_pretraining/pretraining.py`：训练时 SMILES 随机化，遮盖比例默认 0.15，被遮位置直接换成 mask token |
| 成对数据 | Hugging Face dataset `dzjxzyd/peptide_UniRef50_0_50_with_smiles_clean_tokenized` | 约 200 万行；列 `Cluster ID`、`Length`、`Identity`、`Reference sequence`、`smiles`、`smiles_tokenized` |
| 修饰肽 | GitHub `clinfo/HELM-BERT`（commit `790c35e`）的 `data/mlm/` | `chembl_deduplicated.csv` 21,960 行、`cremp_deduplicated.csv` 36,195、`propedia_deduplicated.csv` 9,117、`cycpeptmpdb_deduplicated.csv` 7,988；每个文件都有 `normalized_smiles` 列 |
| 评测 | 见评测规范 | |

SMILES 编码器的用法（仓库 README）：`AutoTokenizer.from_pretrained(name, trust_remote_code=True)`，`AutoModel.from_pretrained(name, trust_remote_code=True, use_safetensors=True)`，输入 `input_ids` 和 `attention_mask`，输出里有 `logits`（遮盖预测）、`last_hidden_state`、`mean_pool`。特殊 token：`[PAD]=0 [UNK]=1 [CLS]=2 [SEP]=3 [MASK]=4`。同一系列还有 `-mtr-`、`-hybrid-` 两种训练方式和 `base`（768 维、24 层）、`large`（1,024 维、32 层）两个更大的尺寸。这里选 `mlm-small`，因为它带遮盖预测头（第 6 节要用），大小也适合一张 L40S。

成对数据我核对了预览里的 3 行：`smiles` 一列和 RDKit 的 `Chem.MolToSmiles(Chem.MolFromSequence(seq))` 输出完全相同。`smiles_tokenized` 是按原子切好的字符串，本方案用不到。

token 数（实测，用仓库里 `tokenizer/build_tokenizer/tokenizer.json`，词表 405）：天然肽平均每个 residue 5.2 个 token，50 个 residue 的肽约 260 个，300 条随机序列里最多 300 个，全是色氨酸的极端情况是 603 个。所以 50 以内的天然肽不会超过 768。Hugging Face 上发布的 tokenizer 是否和仓库里这一份完全一致，我没有核对，实现时用发布的 tokenizer 重新统计一次。

没有核实的一件事：PeptideCLM-2 的预训练数据（README 的 Datasets 一节给了下载链接）里具体有哪些文件、多大。许可方面，HELM-BERT 仓库和 PeptideCLM-2 的模型都是 MIT 许可。

## 3. 环境和工程约定

- Python 3.11，PyTorch 2.x（CUDA 12），`transformers`、`tokenizers`、`SmilesPE`（PeptideCLM-2 仓库里的 tokenizer 代码 import 了它，Hugging Face 上发布的 tokenizer 很可能同样需要）、`rdkit`、`datasets`、`pandas`、`pyarrow`、`scikit-learn`、`huggingface_hub`。
- `trust_remote_code=True` 会执行模型仓库里的 Python 代码。先把模型仓库下载到本地，把模型定义和 tokenizer 的代码读一遍，记下 commit，之后加载时用 `revision=<commit>` 固定。
- 外部仓库固定到上表的 commit，clone 到 `third_party/` 下，不改动。
- 代码仓库建议结构：`data/`、`model/`、`train/`、`diag/`、`eval/`、`configs/`、`results/`、`tests/`。
- 每次运行保存：配置、代码 commit、随机种子、日志（每 200 步一行，含每一项 loss、温度、batch 内检索准确率）、每 5,000 步一个 checkpoint。
- 混合精度用 bf16。

## 4. 数据

1. 成对数据。读 `Reference sequence` 和 `smiles` 两列。随机抽 10,000 行核对 `smiles` 等于 `MolToSmiles(MolFromSequence(seq))`；丢掉含 20 种标准字母以外字符的序列并计数。固定随机种子留出 20,000 对做验证和诊断。
2. SMILES 的写法。训练时每个样本一半概率用数据里的 canonical SMILES，一半概率用 `Chem.MolToSmiles(mol, doRandom=True)` 的随机写法。PeptideCLM-2 自己的预训练也是随机化的。随机化放在 DataLoader 的 worker 里做，至少 12 个 worker；先单独测数据管线的吞吐，不能低于模型的吞吐。
3. 保留池。这是一批不参与对齐、只用来让 SMILES 编码器继续做遮盖预测的分子，目的是防止它在对齐过程中丢掉天然肽以外的化学知识。
   - 首选：PeptideCLM-2 自己的预训练数据，随机抽 20 万条。
   - 拿不到就用 HELM-BERT 的 `chembl`、`cremp`、`propedia` 三个文件的 `normalized_smiles`。
   - 两种情况都要按评测规范第 9 节去重：去掉和 5 个非天然数据集 canonical SMILES 相同的分子；`cycpeptmpdb_deduplicated.csv` 整个不用。
   - 保留池自己再留出 2,000 条做验证。
4. 原始 PeptideCLM-2 的预训练数据里有没有 PepBenchmark 非天然数据集的分子，我们控制不了。如果拿得到它的预训练数据，统计一下重叠比例写进报告。

## 5. 模型

```
h_a = PepBERT.encode(序列)，去掉 [SOS]、[EOS] 后对 residue 取平均      # 320 维，冻结
z_a = normalize(g_a(h_a))            g_a: Linear(320,512) → GELU → Linear(512,256)
h_s = PeptideCLM-2(SMILES).last_hidden_state 按 attention_mask 取平均   # 512 维，训练
z_s = normalize(g_s(h_s))            g_s: Linear(512,512) → GELU → Linear(512,256)
```

- 序列编码器全程冻结、eval 模式。它在字母输入上的表现因此不变，评测规范里的 P 行同时就是本方案“序列输入”的结果。
- 所有训练序列的 `h_a` 预先算好存盘（约 200 万乘 320 维，float16 约 1.2 GB），训练时直接读。
- 输出里的 `mean_pool` 如果和“按 attention_mask 取平均”逐元素一致就直接用，不一致就自己算。

## 6. 训练目标

1. `L_clip`。batch 内的双向 InfoNCE：每个 SMILES 向量要在这一批序列向量里找到自己的那条，反方向相同。温度可学习，初值 0.07，限制在 0.01 到 0.5。
2. 难负例。batch 里随机取的其他肽和自己差别太大，只靠它们，模型凭长度和氨基酸组成就能分开，学不到 residue 级的对应。所以对每条序列再造 4 条突变序列作为额外的负例，只加在“SMILES 找序列”这个方向：每条突变序列替换 1 到 2 个位置；一半的替换取自相近的对（I/L/V 之间、D/E、K/R、N/Q、S/T、F/Y），一半随机。突变序列的 `h_a` 现算，序列编码器很小，开销可以忽略。
3. `L_ret`。每一步另取 64 条保留池分子，SMILES 随机化，随机遮 15% 的 token（直接换成 `[MASK]`，和 PeptideCLM-2 原来的做法一致），用模型自己的 `logits` 算交叉熵。

总 loss：`L_clip + 1.0·L_ret`。

## 7. 训练配置和运行清单

- AdamW，weight decay 0.01。SMILES 编码器学习率 5e-5；两个投影头和温度 5e-4。warmup 2,000 步，余弦降到 0。梯度裁剪 1.0。bf16。
- batch 256 对。显存不够就先开 gradient checkpointing，再不够才减 batch；batch 小于 128 时在报告里写明，因为对比学习对 batch 大小敏感。
- 5 个 epoch，约 3.8 万步。

| 运行 | 内容 | 用途 |
|---|---|---|
| B0 | 原始 `peptideclm-2-mlm-small`，不训练 | 对照 |
| B1 | 第 6 节的全部三项 | 主结果 |
| B1-noRet | B1 去掉 `L_ret` | 检验保留池有没有用，回答 Q2 的一半 |
| B1-noHard（可选） | B1 去掉难负例 | 检验难负例的作用 |

时间粗估（假设，未实测）：天然肽平均 30 个 residue、约 160 个 token，5 个 epoch 约 15.6 亿 token。如果这个 3,200 万参数的模型在 L40S 上训练吞吐是每秒 10 万 token，B1 约 4.5 到 5 小时，B1-noRet 略少。每秒 10 万是我的猜测。正式开跑前先用 500 步测出真实吞吐再重算，把重算结果写进日志。

## 8. 内部诊断

每 5,000 步和训练结束时各跑一次，只需要前向。结果写进 `results/diag.csv`。B0 没有投影头，E1 到 E3 对它不适用，E4 适用。

- E1 检索。留出的 20,000 对分成 20 组，每组 1,000 对。报告两个方向的 top-1 和 top-10 命中率。
- E2 突变判别。对留出的每条肽，造 20 条只差一个位置的突变序列，看它的 SMILES 向量是否离自己的序列向量最近。随机水平是 1/21。分“相近替换”和“随机替换”两类报告。
- E3 对修饰的敏感度。对留出的 2,000 条肽，用 RDKit 各造两种修饰版本：把一个 residue 的 α 碳手性翻转（变成 D 型）；给一个主链酰胺 N 加甲基。比较三种 SMILES 向量到“自己的序列向量”的余弦相似度：原肽、修饰版本、随机另一条肽。期望的顺序是原肽最高、修饰版本略低、随机肽低得多。如果修饰版本和原肽完全分不开，说明对齐把 SMILES 编码器训成了看不见立体化学和 N-甲基，这对修饰肽任务是坏信号。
- E4 保留。保留池验证集上的遮盖预测 loss，B0、B1、B1-noRet 并排。

## 9. PepBenchmark 评测

流程、seed、超参数、结果文件格式全部按评测规范。本方案要交的行：P、B0、B1、B-X。

- P：PepBERT-large 加分类头，整体微调，字母输入，26 个天然数据集。
- B0、B1：读 `smiles.csv`，SMILES 编码器加分类头整体微调，31 个数据集。pooled 向量用 `h_s`（512 维，不过投影头），B0 和 B1 的做法完全相同。评测时用 canonical SMILES，不做随机化。最大长度按评测规范取数据集最长样本加 5。天然数据集预期不会超过 768，非天然数据集的长度我没有统计；超过模型上限 2,048 的样本数要报告，预期是 0。
- B-X：冻结两个编码器，取 `z_a` 和 `z_s`。在训练集的 `z_a` 上训练线性探针（分类用 scikit-learn 的逻辑回归，回归用岭回归，正则强度在验证集上从 4 到 5 个值里选），然后分别在测试集的 `z_a` 和 `z_s` 上测；反方向再做一遍。一共四个数：序列训序列测、SMILES 训 SMILES 测、序列训 SMILES 测、SMILES 训序列测。只用 CPU，26 个天然数据集全做。
- 可选：非天然数据集上把 `z_s` 和“天然类似物序列的 `z_a`”拼起来做探针，看序列一侧能不能补充信息。非天然数据集的 `fasta.csv` 就是天然类似物序列。

G1 之前只在 Q10 子集上评 B0、B1、B1-noRet 和 P。

## 10. 决策点 G1

B1 和 B1-noRet 训完、Q10 评完后停下来写一页报告，等人确认再继续。报告回答：

| 问题 | 看什么 | 我建议的判定线 |
|---|---|---|
| Q1 | Q10 的 5 个天然分类数据集，SMILES 输入，B1 对 B0 的配对差；B1 离 P 和 ESM2-8M（这 5 个的平均是 81.6）还差多少 | B1 比 B0 高 2.0 AUC 以上 |
| Q2 | `nc-cpp_pampa` 的 MAE 和两个非天然分类数据集，B1 对 B0、B1 对 B1-noRet；E3；E4 | B1 不比 B0 差 0.01 MAE 或 0.5 AUC 以上 |
| Q3 | E1、E2、B-X | E1 的 top-1 在 90% 以上；E2 明显高于 1/21；跨编码器的探针比同一编码器的探针低不超过 3 AUC |

对应的处理：

- E1 很高、E2 接近随机、Q1 不过：对齐只学到了长度和组成这类粗特征。把每条序列的突变负例从 4 条加到 16 条，延长训练，再评一次。
- Q2 不过，或者 E3 显示修饰版本和原肽分不开：提高 `L_ret` 的权重或每步的保留池条数；把 SMILES 编码器的学习率降到 2e-5；或者冻结它靠近输入的一半层。
- Q1 过、Q2 持平：这是预期中最可能的结果，直接进第二阶段。

## 11. 第二阶段

G1 确认后做：

1. 完整 PepBenchmark：B0、B1 各 31 个数据集，P 26 个，B-X 26 个。按评测规范的粗估，B0、B1 各约 5 小时，P 约 2 小时。
2. 汇总表和最终报告。

以下扩展默认不做，每一项单独报告预计时长、等确认后再做：

- 成对数据换成 `dzjxzyd/UniParc_len_0_50` 的 1,920 万条（列 `Sequence`，SMILES 现算），训 3 个 epoch。按第 7 节的假设约 25 小时。
- SMILES 编码器换成 `aaronfeller/peptideclm-2-mlm-base`（约 1.14 亿参数）。训练和评测时间约为 small 的 3 倍（假设）。
- 弱配对：让修饰肽也进入对齐，把修饰肽的 SMILES 和它的“天然类似物序列”配成对，权重调低。类似物序列由 HELM 里每个 monomer 的天然类似物拼出，数据来自 HELM-BERT 语料（去重规则同前）。PepBenchmark 的非天然数据集不能用来做这件事。
- 序列编码器解冻最后两层一起训练。解冻后 P 行不再等于本方案的序列输入结果，需要另跑一行。

## 12. 交付物

1. 代码仓库，含 `tests/`（编码器加载和取向量的测试、突变和修饰变体生成的测试、去重规则的测试）。
2. 每个运行的配置、日志、最终 checkpoint（SMILES 编码器、两个投影头、温度）。
3. `results/pepbench_long.csv`、`results/diag.csv`，以及按论文表 2、3、4 格式排的汇总表。
4. G1 报告和最终报告，各不超过两页：逐条回答 Q1 到 Q3，列出实测吞吐和实际用掉的 GPU 小时，列出和本文档不一致的地方及原因。

## 13. 已知风险

| 风险 | 怎么发现 | 怎么处理 |
|---|---|---|
| 对齐只学到粗特征 | E1 高而 E2 低 | 增加难负例，延长训练 |
| SMILES 编码器丢掉修饰肽的化学知识 | E3、E4，非天然数据集上 B1 低于 B0 | 加大保留池的比重，降低学习率，冻结部分层 |
| SMILES 随机化和 tokenizer 拖慢数据管线 | GPU 利用率低 | 加 worker，或离线预先生成每条肽的若干随机写法 |
| batch 太小导致对比学习效果差 | batch 内检索准确率上不去 | gradient checkpointing，或把最近若干步的序列向量存下来当额外负例 |
| 评测流程的学习率 5e-5 对这个模型不合适 | B0 微调时训练 loss 下降很慢，或结果普遍接近随机 | 原样流程照跑，另报一组调过的流程 |
| `trust_remote_code` 执行了未审阅的代码 | 无 | 按第 3 节先读代码、固定 commit |

## 14. 和方案 A 的分工

- 方案 A 的模型按 residue 组织输入，修饰肽要先有 HELM 才能输入。本方案的 SMILES 编码器接受任意分子的 SMILES，不需要 HELM。
- 两个方案的结果通过评测规范第 5 节的 P 行互相核对：两边各自跑已发布的 PepBERT-large，逐 seed 的结果应当一致。
