# 《智能系统》作业2 任务②: IMDB 影评情感分类(RNN/LSTM) 
# 用法: python text_starter.py --model rnn --seed 1093 --student-id 2024611093
#       python text_starter.py --model lstm --seed 1093 --student-id 2024611093

import argparse  # 导入命令行参数解析库，便于不改代码就切换模型和超参数
import os  # 导入操作系统接口，用于创建数据目录、判断文件是否存在
import time  # 导入时间库，用于打印运行日期和统计耗时
import urllib.request  # 导入标准库的下载工具，用于下载 IMDB 数据

import matplotlib  # 导入绘图库主模块
import numpy as np  # 导入 NumPy，用于读取和处理数据
import torch  # 导入 PyTorch 核心库
from torch import nn  # 导入神经网络模块，提供 Embedding、RNN、LSTM 等层
from torch.utils.data import DataLoader, TensorDataset  # 导入数据集包装与按批加载工具

matplotlib.use("Agg")  # 使用无界面后端，保证在服务器/无显示器环境下也能保存图片
import matplotlib.pyplot as plt  # 导入 pyplot 接口，用于画曲线

IMDB_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/imdb.npz"  # Keras 官方提供的已分词 IMDB 数据(约17 MB)，单词已转为整数编号


def load_imdb(vocab, n_train, n_test, seed):  # 读取 IMDB 并随机抽取子集，返回整数序列列表和标签
    os.makedirs("data", exist_ok=True)  # 确保 data 目录存在
    path = os.path.join("data", "imdb.npz")  # 本地缓存路径
    if not os.path.exists(path):  # 如果本地还没有数据文件
        urllib.request.urlretrieve(IMDB_URL, path)  # 下载数据文件
    d = np.load(path, allow_pickle=True)  # 读取 npz；序列长度不一，以对象数组存储，需要 allow_pickle
    rng = np.random.default_rng(seed)  # 带种子的随机数生成器，保证每次抽到同一批样本
    tr = rng.choice(len(d["x_train"]), n_train, replace=False)  # 从 25000 条训练影评中随机抽 n_train 条
    te = rng.choice(len(d["x_test"]), n_test, replace=False)  # 从 25000 条测试影评中随机抽 n_test 条
    clip = lambda seqs: [[w if w < vocab else 2 for w in s] for s in seqs]  # 编号>= vocab 的低频词替换为2(未登录词 OOV)
    return clip(d["x_train"][tr]), d["y_train"][tr], clip(d["x_test"][te]), d["y_test"][te]  # 返回训练/测试序列与标签(1正面,0负面)


def pad_or_truncate(seqs, maxlen):  # 把长短不一的序列统一成 maxlen 长度
    # >>> TODO-1 开始: 长于 maxlen 的保留最后 maxlen 个词; 短于 maxlen 的在左侧补 0
    np_arr = np.zeros((len(seqs), maxlen), dtype=np.int64)  # 创建(样本数, maxlen)全0整型数组，默认用0填充左侧空余位置
    for i, seq in enumerate(seqs):  # 逐条遍历每条影评的整数词编号序列
        s = seq[-maxlen:]  # 超长时截取末尾最后 maxlen 个词（影评结尾通常包含总结性情感）
        if len(s) > 0:  # 避免空序列时 -len(s) 变为 0 导致切片覆盖整行
            np_arr[i, -len(s):] = s  # 将有效词序列右对齐放入行末，使最后一个词位于最右端时间步
    return torch.from_numpy(np_arr)  # 转为 PyTorch LongTensor 张量以匹配 nn.Embedding 输入要求
    # <<< TODO-1 结束


class RNNClassifier(nn.Module):  # 普通 RNN 文本分类模型(已给出完整实现，可作为 LSTM 的参照)
    def __init__(self, vocab, embed=64, hidden=64):  # 构造函数: 词表大小、词向量维度、隐藏层大小
        super().__init__()  # 调用父类构造函数
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)  # 词嵌入层: 整数编号 -> 稠密向量，填充符的向量不参与训练
        self.rnn = nn.RNN(embed, hidden, batch_first=True)  # 单层 RNN，输入形状 (批, 时间, embed)
        self.fc = nn.Linear(hidden, 1)  # 输出层: 隐藏状态 -> 1 个 logit(正面情感的打分)

    def forward(self, x):  # 前向传播，x 形状 (批, maxlen)
        out, h_n = self.rnn(self.emb(x))  # 先查词向量，再送入 RNN
        return self.fc(out[:, -1, :]).squeeze(-1)  # 取最后时刻输出做分类，压缩成 (批,)


class LSTMClassifier(nn.Module):  # LSTM 文本分类模型(学生完成)
    def __init__(self, vocab, embed=64, hidden=64):  # 构造函数参数与 RNNClassifier 相同，保证对比公平
        super().__init__()  # 调用父类构造函数
        # >>> TODO-2 开始: 定义词嵌入层、LSTM 层和输出层(参照 RNNClassifier)
        # 提示: 依次定义 self.emb = nn.Embedding(vocab, embed, padding_idx=0)、self.lstm = nn.LSTM(embed, hidden, batch_first=True)、self.fc = nn.Linear(hidden, 1)
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)  # 词嵌入层: 整数编号 -> 稠密向量，填充符的向量不参与训练
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)  # 单层 LSTM，输入形状 (批, 时间, embed)
        self.fc = nn.Linear(hidden, 1)  # 输出层: 隐藏状态 -> 1 个 logit(正面情感的打分)
        # <<< TODO-2 结束

    def forward(self, x):  # 前向传播，x 形状 (批, maxlen)
        # >>> TODO-3 开始: 完成 LSTM 的前向传播
        # 提示: 先 self.emb(x) 查词向量再送入 self.lstm; 取 out[:, -1, :] 经 self.fc 后用 .squeeze(-1) 压成 (批,)
        out, (h_n, c_n) = self.lstm(self.emb(x))  # 先查词向量再送入 LSTM；LSTM 额外返回细胞状态 c_n，故用元组接收
        return self.fc(out[:, -1, :]).squeeze(-1)  # 取最后时刻输出做分类，压缩成 (批,)
        # <<< TODO-3 结束


def run_epoch(model, loader, loss_fn, optimizer=None):  # 跑一轮数据; 传入 optimizer 时训练，否则只评估
    training = optimizer is not None  # 根据是否传入优化器判断当前是训练还是评估
    model.train(training)  # 设置模型模式
    total_loss, correct, n = 0.0, 0, 0  # 累计损失、预测正确数、样本数
    for x, y in loader:  # 逐批取数据
        with torch.set_grad_enabled(training):  # 训练时计算梯度，评估时关闭
            logits = model(x)  # 前向传播得到 logit
            loss = loss_fn(logits, y)  # 计算二分类交叉熵损失
            if training:  # 只有训练时才更新参数
                optimizer.zero_grad()  # 清空旧梯度
                loss.backward()  # 反向传播
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 梯度裁剪，防止 RNN 梯度爆炸
                optimizer.step()  # 更新参数
        total_loss += loss.item() * len(y)  # 按样本数累加损失
        correct += ((logits > 0).float() == y).sum().item()  # logit > 0 判为正面，统计预测正确的个数
        n += len(y)  # 累加样本数
    return total_loss / n, correct / n  # 返回平均损失和准确率


def main():  # 主函数: 串联数据、模型、训练、评估
    p = argparse.ArgumentParser()  # 创建参数解析器
    p.add_argument("--model", choices=["rnn", "lstm"], default="rnn")  # 模型类型
    p.add_argument("--vocab", type=int, default=10000)  # 词表大小: 只保留最常见的 10000 个词
    p.add_argument("--maxlen", type=int, default=200)  # 序列长度: 每条影评截断/补齐到 200 个词，可做对比实验
    p.add_argument("--hidden", type=int, default=64)  # 隐藏层大小，可做对比实验
    p.add_argument("--n-train", type=int, default=5000)  # 训练子集大小，控制 CPU 训练时间
    p.add_argument("--n-test", type=int, default=2000)  # 测试子集大小
    p.add_argument("--epochs", type=int, default=5)  # 训练轮数
    p.add_argument("--lr", type=float, default=2e-3)  # 学习率
    p.add_argument("--seed", type=int, default=1093)  # 随机种子，作业要求取学号后 4 位
    p.add_argument("--student-id", default="2024611093")  # 学号，打印在输出中供截图核验
    args = p.parse_args()  # 解析命令行参数

    print("学号:", args.student_id, "日期:", time.strftime("%Y-%m-%d %H:%M"))  # 打印学号与运行时间，作为截图凭证
    torch.manual_seed(args.seed)  # 固定随机种子，使初始化与批次顺序可复现
    xtr, ytr, xte, yte = load_imdb(args.vocab, args.n_train, args.n_test, args.seed)  # 读取数据子集
    print(f"训练 {len(xtr)} 条, 测试 {len(xte)} 条, 训练集正面比例 {ytr.mean():.2f}, 影评平均长度 {np.mean([len(s) for s in xtr]):.0f} 词")  # 打印数据概况
    Xtr, Xte = pad_or_truncate(xtr, args.maxlen), pad_or_truncate(xte, args.maxlen)  # 统一序列长度
    Ytr, Yte = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yte, dtype=torch.float32)  # 标签转为浮点张量(BCE 损失需要)
    train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)  # 训练集按批加载并打乱
    test_loader = DataLoader(TensorDataset(Xte, Yte), batch_size=256)  # 测试集按批加载，不打乱

    Model = RNNClassifier if args.model == "rnn" else LSTMClassifier  # 根据参数选择模型类
    model = Model(args.vocab, hidden=args.hidden)  # 实例化模型
    print(f"模型 {args.model}, 参数量 {sum(p.numel() for p in model.parameters())}")  # 打印参数量
    loss_fn = nn.BCEWithLogitsLoss()  # 二分类损失，内部自带 sigmoid，数值更稳定
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)  # Adam 优化器
    hist = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}  # 记录每轮的损失与准确率
    start = time.time()  # 记录训练开始时间
    for epoch in range(1, args.epochs + 1):  # 按轮训练
        tl, ta = run_epoch(model, train_loader, loss_fn, optimizer)  # 训练一轮
        vl, va = run_epoch(model, test_loader, loss_fn)  # 在测试子集上评估
        for k, v in zip(hist, (tl, vl, ta, va)):  # 把四个数值依次存入记录字典
            hist[k].append(v)  # 追加到对应列表
        print(f"epoch {epoch}: train_loss={tl:.4f} train_acc={ta:.3f} test_loss={vl:.4f} test_acc={va:.3f}")  # 打印本轮结果
    print(f"训练耗时 {time.time() - start:.1f} 秒")  # 打印总耗时

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))  # 创建一行两列的画布
    axes[0].plot(hist["train_loss"], label="train")  # 左图: 训练损失
    axes[0].plot(hist["test_loss"], label="test")  # 左图: 测试损失
    axes[0].set_xlabel("epoch")  # 横轴标签
    axes[0].set_ylabel("BCE loss")  # 纵轴标签
    axes[0].legend()  # 显示图例
    axes[1].plot(hist["train_acc"], label="train")  # 右图: 训练准确率
    axes[1].plot(hist["test_acc"], label="test")  # 右图: 测试准确率
    axes[1].set_xlabel("epoch")  # 横轴标签
    axes[1].set_ylabel("accuracy")  # 纵轴标签
    axes[1].legend()  # 显示图例
    fig.suptitle(f"IMDB / {args.model}")  # 总标题
    fig.tight_layout()  # 自动调整子图间距
    fig.savefig(f"imdb_{args.model}.png", dpi=120)  # 保存图片供报告使用


if __name__ == "__main__":  # 仅当直接运行本文件时才执行
    main()  # 调用主函数