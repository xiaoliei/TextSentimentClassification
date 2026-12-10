# 《智能系统》作业 2 任务②：IMDB 影评情感分类（RNN / LSTM）

- **任务内容**：基于 PyTorch 实现普通循环神经网络（`RNN`）与长短期记忆网络（`LSTM`），完成 IMDB 电影评论二分类（正面 / 负面）情感分析任务
- **学号**：`2024611093`
- **统一随机种子**：`1093`（学号后 4 位）

---

## 1. 环境依赖

建议使用 Python 3.9 及以上版本，核心第三方依赖库如下：

```bash
pip install torch numpy matplotlib
```

* **`torch`**：构建 `Embedding`、`RNN`、`LSTM`、`Linear` 网络层，提供 `BCEWithLogitsLoss` 损失函数与 `Adam` 优化器
* **`numpy`**：读取 `.npz` 数据集、随机抽取固定子集及序列截断/左侧补零对齐
* **`matplotlib`**：在无界面（`Agg`）模式下绘制并保存训练/测试损失与准确率双子图曲线

---

## 2. 数据集说明

* **数据来源**：Keras 官方已分词版 IMDB 影评数据集（`imdb.npz`，约 17 MB），每条影评已映射为按词频排序的整数序列，标签 `1` 表示正面评价、`0` 表示负面评价。
* **自动下载与缓存**：首次运行脚本时，`load_imdb()` 会自动创建 `./data` 目录并从官方地址下载 `data/imdb.npz`，后续运行直接读取本地缓存。
* **子集抽样与序列预处理**：
  * 使用固定随机种子（`--seed 1093`）从原始 25,000 条训练集中抽取 `5,000` 条训练样本，从 25,000 条测试集中抽取 `2,000` 条测试样本。
  * 词表大小默认保留前 `10,000` 个高频词，编号 `>= vocab` 的未登录词（OOV）统一替换为 `2`。
  * `pad_or_truncate()` 将不等长序列统一为 `maxlen`（默认 `200`）：超长序列保留末尾 `maxlen` 个词（保留影评结尾处的总结性情感倾向）；不足 `maxlen` 的序列在左侧补 `0`（右对齐，使最后一个有效词位于最右端时间步）。

---

## 3. 目录结构

```text
TextSentimentClassification/
├── README.md               # 项目说明与运行指南
├── text_starter.py         # 主程序（含数据加载、序列补齐/截断、RNN 与 LSTM 模型定义、训练评估与绘图）
├── compare.py              # 控制变量对比实验脚本（支持模型对比、序列长度对比与 GRU/BiLSTM/Dropout 加分实验）
├── data/                   # 运行时自动创建，缓存 imdb.npz（打包提交时可排除以控制压缩包体积）
├── imdb_rnn.png            # RNN 模型训练与测试损失/准确率曲线图
├── imdb_lstm.png           # LSTM 模型训练与测试损失/准确率曲线图
├── compare_rnn_lstm.png    # RNN vs LSTM 测试损失与准确率同图对比
├── compare_maxlen.png      # 不同序列截断长度（maxlen=50/200/400）对比图
└── compare_bonus.png       # RNN / GRU / LSTM / BiLSTM / LSTM+Dropout 综合对比图
```

---

## 4. 运行命令与输出说明

运行以下任意命令时，终端开头均会打印学号（`2024611093`）与当前运行日期时间，可直接用于实验报告运行截图核验。

### 4.1 单模型训练与评估（`text_starter.py`）

```bash
# 运行基础 RNN 模型（基线对照，生成 imdb_rnn.png）
python text_starter.py --model rnn --seed 1093 --student-id 2024611093

# 运行 LSTM 模型（核心对比，生成 imdb_lstm.png）
python text_starter.py --model lstm --seed 1093 --student-id 2024611093
```

* **默认超参数**：`--vocab 10000`、`--maxlen 200`、`--hidden 64`、`--n-train 5000`、`--n-test 2000`、`--epochs 5`、`--lr 2e-3`

### 4.2 控制变量对比与加分项实验（`compare.py`）

```bash
# 第一组对比：相同设置下对比 RNN 与 LSTM（生成 compare_rnn_lstm.png）
python compare.py --exp model --seed 1093 --student-id 2024611093

# 第二组对比：固定 LSTM，对比不同序列截断长度 maxlen = 50 / 200 / 400（生成 compare_maxlen.png）
python compare.py --exp maxlen --seed 1093 --student-id 2024611093

# 加分项对比：同条件下对比 RNN / GRU / LSTM / BiLSTM / LSTM+Dropout(0.3)（生成 compare_bonus.png）
python compare.py --exp bonus --seed 1093 --student-id 2024611093
```

---

## 5. 可复现性说明

* 程序入口均通过 `torch.manual_seed(args.seed)` 与 `np.random.default_rng(args.seed)` 固定样本抽样、参数初始化及训练集 `DataLoader` 打乱顺序（默认 `seed=1093`）。
* 训练过程中统一采用 `nn.utils.clip_grad_norm_(model.parameters(), 1.0)` 进行梯度裁剪，防止循环网络在长序列上出现梯度爆炸。