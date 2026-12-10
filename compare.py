# 《智能系统》作业2 任务②: 控制变量对比实验脚本（支持模型结构对比、序列长度对比与加分项对比）
# 用法: python compare.py --exp model --seed 1093 --student-id 2024611093
#       python compare.py --exp maxlen --seed 1093 --student-id 2024611093
#       python compare.py --exp bonus --seed 1093 --student-id 2024611093

import argparse  # 导入命令行参数解析库，便于通过 --exp 切换不同对比实验组
import time  # 导入时间库，用于打印运行日期和统计各组实验训练耗时

import matplotlib  # 导入绘图库主模块
import torch  # 导入 PyTorch 核心库，用于固定随机种子和张量类型转换
from torch import nn  # 导入神经网络模块，用于定义二分类损失函数与网络层
from torch.utils.data import DataLoader, TensorDataset  # 导入数据集包装与按批加载工具

matplotlib.use("Agg")  # 使用无界面后端，保证在终端环境下也能正常保存图片
import matplotlib.pyplot as plt  # 导入 pyplot 接口，用于绘制多组测试损失对比曲线

from text_starter import (  # 从骨架脚本导入模型类、数据处理与单轮训练函数
    LSTMClassifier,  # 导入单向 LSTM 基准分类器
    RNNClassifier,  # 导入普通 RNN 基线分类器
    load_imdb,  # 导入 IMDB 数据集读取与子集划分函数
    pad_or_truncate,  # 导入序列定长截断与左侧补零函数
    run_epoch,  # 导入单轮训练与验证评估函数
)  # 导入列表结束


class GRUClassifier(nn.Module):  # GRU 文本分类模型（加分项1：与 RNN、LSTM 做三者同条件对比）
    def __init__(self, vocab, embed=64, hidden=64):  # 构造函数参数与 RNN/LSTM 保持完全一致，保证公平对比
        super().__init__()  # 调用父类构造函数初始化模块
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)  # 词嵌入层：整数编号映射为稠密向量，0号填充符不参与更新
        self.gru = nn.GRU(embed, hidden, batch_first=True)  # 单层门控循环单元 GRU（仅含重置门与更新门，无独立细胞状态）
        self.fc = nn.Linear(hidden, 1)  # 输出层：将最后时间步隐藏状态映射为 1 个情感打分 logit

    def forward(self, x):  # 前向传播，输入 x 形状为 (批大小, maxlen)
        out, h_n = self.gru(self.emb(x))  # 查词向量后送入 GRU；与 RNN 类似仅返回 out 和末态 h_n
        return self.fc(out[:, -1, :]).squeeze(-1)  # 取最后一个时间步输出送入全连接层，压缩为一维 (批大小,)


class BiLSTMClassifier(nn.Module):  # 双向 LSTM 文本分类模型（加分项2：同时捕捉从左到右与从右到左的上下文）
    def __init__(self, vocab, embed=64, hidden=64):  # 构造函数保持单向隐藏维度 hidden=64
        super().__init__()  # 调用父类构造函数
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)  # 词嵌入层，与基准模型保持一致
        self.lstm = nn.LSTM(embed, hidden, batch_first=True, bidirectional=True)  # 开启 bidirectional=True，前向与后向隐藏状态会拼接输出
        self.fc = nn.Linear(hidden * 2, 1)  # 双向拼接后特征维度翻倍为 2*hidden，全连接层输入维度须同步设为 hidden*2

    def forward(self, x):  # 前向传播，输入 x 形状为 (批大小, maxlen)
        out, (h_n, c_n) = self.lstm(self.emb(x))  # out 形状变为 (批大小, maxlen, hidden*2)
        feat = torch.cat([h_n[-2], h_n[-1]], dim=1)  # 拼接前向最后时刻状态 h_n[-2] 与反向最后时刻状态 h_n[-1]，形状 (批大小, hidden*2)
        return self.fc(feat).squeeze(-1)  # 送入全连接层得到情感打分并压缩为 (批大小,)


class LSTMDropoutClassifier(nn.Module):  # 带 Dropout 的 LSTM 模型（加分项3：验证正则化对过拟合的缓解作用）
    def __init__(self, vocab, embed=64, hidden=64, dropout_p=0.3):  # 新增 dropout_p=0.3 控制全连接层前的随机失活比例
        super().__init__()  # 调用父类构造函数
        self.emb = nn.Embedding(vocab, embed, padding_idx=0)  # 词嵌入层，与基准模型保持一致
        self.lstm = nn.LSTM(embed, hidden, batch_first=True)  # 单层 LSTM 层，结构与基准一致
        self.dropout = nn.Dropout(p=dropout_p)  # Dropout 层：训练时随机置零 30% 隐藏特征，抑制训练后期过拟合
        self.fc = nn.Linear(hidden, 1)  # 输出层：将正则化后的隐藏状态映射为 1 个情感打分

    def forward(self, x):  # 前向传播，输入 x 形状为 (批大小, maxlen)
        out, (h_n, c_n) = self.lstm(self.emb(x))  # 先查词向量再送入 LSTM 得到序列输出与最终状态
        feat = self.dropout(out[:, -1, :])  # 对最后时间步输出施加 Dropout（评估阶段 model.eval() 下自动关闭）
        return self.fc(feat).squeeze(-1)  # 送入全连接层输出情感打分并压缩为 (批大小,)


def parse_args():  # 解析命令行参数，支持切换实验类型与统一超参数
    p = argparse.ArgumentParser(description="IMDB 情感分类控制变量对比实验")  # 创建命令行参数解析器
    p.add_argument("--exp", choices=["model", "maxlen", "bonus"], default="model", help="实验组选择: model对比RNN与LSTM, maxlen对比序列长度, bonus为GRU/BiLSTM/Dropout加分对比")  # 指定当前运行的对比实验类型
    p.add_argument("--epochs", type=int, default=5, help="每组实验训练轮数")  # 统一控制训练轮数，保证各组对比公平
    p.add_argument("--seed", type=int, default=1093, help="随机种子（取学号后4位）")  # 统一随机种子，确保实验可复现
    p.add_argument("--student-id", default="2024611093", help="学号，打印在终端供截图核验")  # 学号字符串，用于打印运行凭证
    return p.parse_args()  # 返回解析后的命令行参数对象


def run_single_setting(label, Model, vocab, hidden, train_loader, test_loader, epochs, lr, seed):  # 在固定设置下训练单组模型并返回指标历史
    torch.manual_seed(seed)  # 每组实验开始前重置随机种子，保证参数初始化与训练集洗牌顺序一致
    model = Model(vocab, hidden=hidden)  # 实例化当前指定的循环神经网络模型
    num_params = sum(p.numel() for p in model.parameters())  # 统计当前模型的可训练参数总量，用于填入报告对比表
    print(f"\n--- 开始训练 [{label}] (参数量: {num_params}) ---")  # 打印当前实验组名称与总参数量

    loss_fn = nn.BCEWithLogitsLoss()  # 二分类带 Logits 的交叉熵损失函数，内部自带 sigmoid 更稳定
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 使用 Adam 优化器更新模型权重

    hist = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}  # 初始化字典记录每轮训练与测试的损失和准确率
    start_time = time.time()  # 记录当前实验组训练开始时间戳
    for epoch in range(epochs):  # 循环训练指定轮数
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)  # 在训练集上执行一轮前向与反向传播更新
        test_loss, test_acc = run_epoch(model, test_loader, loss_fn)  # 在测试集上执行一轮评估，关闭梯度不更新参数
        hist["train_loss"].append(train_loss)  # 保存本轮训练损失
        hist["train_acc"].append(train_acc)  # 保存本轮训练准确率
        hist["test_loss"].append(test_loss)  # 保存本轮测试损失
        hist["test_acc"].append(test_acc)  # 保存本轮测试准确率
        print(f"[{label}] Epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")  # 打印本轮详细指标

    elapsed = time.time() - start_time  # 计算当前实验组总训练耗时（秒）
    print(f"[{label}] 训练完成，总耗时: {elapsed:.2f} 秒")  # 打印总耗时，用于填入对比实验表格
    return hist, num_params, elapsed  # 返回历史指标字典、总参数量与总训练耗时


def main():  # 主函数：加载统一数据集并根据 --exp 分发执行对应对比实验与绘图
    args = parse_args()  # 获取命令行传入的实验参数
    vocab = 10000  # 词表大小，与默认骨架设置保持一致
    hidden = 64  # 循环层隐藏状态维度，与默认骨架设置保持一致
    lr = 2e-3  # Adam 优化器学习率，与默认骨架设置保持一致

    print("学号:", args.student_id, "日期:", time.strftime("%Y-%m-%d %H:%M"), "实验组:", args.exp)  # 打印学号、运行日期与实验组别作为截图凭证

    xtr, ytr, xte, yte = load_imdb(vocab=vocab, n_train=5000, n_test=2000, seed=args.seed)  # 读取并按固定种子抽取同一批 IMDB 训练与测试子集
    Ytr = torch.tensor(ytr, dtype=torch.float32)  # 将训练集标签转为 float32 张量以匹配二分类损失函数
    Yte = torch.tensor(yte, dtype=torch.float32)  # 将测试集标签转为 float32 张量

    results = {}  # 存储当前对比实验中各组设置的训练与测试历史曲线
    if args.exp == "model":  # 第一组必做对比实验：固定序列长度 maxlen=200，对比 RNN 与 LSTM
        maxlen = 200  # 统一固定序列截断/补齐长度为 200
        Xtr = pad_or_truncate(xtr, maxlen)  # 将训练集变长序列统一规整为 (5000, 200) 张量
        Xte = pad_or_truncate(xte, maxlen)  # 将测试集变长序列统一规整为 (2000, 200) 张量
        train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)  # 封装训练集加载器，批大小 64
        test_loader = DataLoader(TensorDataset(Xte, Yte), batch_size=256, shuffle=False)  # 封装测试集加载器，批大小 256

        for name, Model in [("RNN", RNNClassifier), ("LSTM", LSTMClassifier)]:  # 依次在完全相同条件下训练 RNN 与 LSTM
            hist, _, _ = run_single_setting(name, Model, vocab, hidden, train_loader, test_loader, args.epochs, lr, args.seed)  # 运行单组模型训练与评估
            results[name] = hist  # 保存当前模型的指标曲线

        title = "IMDB Test Loss Comparison: RNN vs LSTM"  # 设置模型对比图标题
        save_path = "compare_rnn_lstm.png"  # 设置模型对比图保存文件名
    elif args.exp == "bonus":  # 加分项综合对比实验：在相同设置下对比 RNN、GRU、LSTM、BiLSTM 与 LSTM+Dropout
        maxlen = 200  # 固定序列截断长度为 200，与基准一致
        Xtr = pad_or_truncate(xtr, maxlen)  # 生成训练集张量 (5000, 200)
        Xte = pad_or_truncate(xte, maxlen)  # 生成测试集张量 (2000, 200)
        train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)  # 封装训练集加载器
        test_loader = DataLoader(TensorDataset(Xte, Yte), batch_size=256, shuffle=False)  # 封装测试集加载器

        bonus_models = [  # 定义五种循环网络结构变体列表，用于公平对比门控机制、双向结构与 Dropout
            ("RNN", RNNClassifier),  # 基础循环网络基线
            ("GRU", GRUClassifier),  # 门控循环单元（加分项1）
            ("LSTM", LSTMClassifier),  # 单向长短期记忆网络基准
            ("BiLSTM", BiLSTMClassifier),  # 双向长短期记忆网络（加分项2）
            ("LSTM+Dropout", LSTMDropoutClassifier),  # 单向 LSTM 叠加 Dropout 正则化（加分项3）
        ]  # 模型列表结束
        for name, Model in bonus_models:  # 依次在相同超参数与种子下训练各模型
            hist, _, _ = run_single_setting(name, Model, vocab, hidden, train_loader, test_loader, args.epochs, lr, args.seed)  # 运行单组模型
            results[name] = hist  # 记录当前模型的训练与测试历史

        title = "IMDB Test Loss Comparison: RNN / GRU / LSTM / BiLSTM / Dropout"  # 设置加分对比图标题
        save_path = "compare_bonus.png"  # 设置加分对比图保存路径
    else:  # 第二组可选对比实验：固定 LSTM 模型，对比不同序列截断长度 maxlen = 50 / 200 / 400
        for mlen in [50, 200, 400]:  # 依次测试短、中、长三种序列截断长度
            Xtr = pad_or_truncate(xtr, mlen)  # 按当前 mlen 重新截断或左补零生成训练集张量 (5000, mlen)
            Xte = pad_or_truncate(xte, mlen)  # 按当前 mlen 重新截断或左补零生成测试集张量 (2000, mlen)
            train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)  # 封装当前长度的训练集加载器
            test_loader = DataLoader(TensorDataset(Xte, Yte), batch_size=256, shuffle=False)  # 封装当前长度的测试集加载器

            label = f"maxlen={mlen}"  # 生成当前实验组的图例标签名称
            hist, _, _ = run_single_setting(label, LSTMClassifier, vocab, hidden, train_loader, test_loader, args.epochs, lr, args.seed)  # 固定使用 LSTM 训练当前序列长度
            results[label] = hist  # 保存当前序列长度下的指标曲线

        title = "IMDB LSTM Test Loss Comparison: Different Sequence Lengths"  # 设置序列长度对比图标题
        save_path = "compare_maxlen.png"  # 设置序列长度对比图保存文件名

    epoch_ticks = range(1, args.epochs + 1)  # 生成 1 到 epochs 的轮次刻度作为横坐标
    markers = ["o", "s", "^", "D", "v"]  # 为最多 5 条对比曲线准备各不相同的点标记样式
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))  # 创建 1 行 2 列双子图画布，左侧画测试损失，右侧画测试准确率

    for idx, (label, hist) in enumerate(results.items()):  # 遍历当前实验组的所有配置结果
        mk = markers[idx % len(markers)]  # 为当前实验组分配对应的折线点标记
        ax1.plot(epoch_ticks, hist["test_loss"], marker=mk, label=label)  # 在左子图绘制测试集二分类交叉熵损失曲线
        ax2.plot(epoch_ticks, hist["test_acc"], marker=mk, label=label)  # 在右子图同步绘制测试集分类准确率曲线

    ax1.set_xlabel("Epoch")  # 设置左子图横轴名称为训练轮数
    ax1.set_ylabel("Test BCE Loss")  # 设置左子图纵轴名称为测试集损失
    ax1.set_title(f"{title} (Loss)")  # 设置左子图标题
    ax1.set_xticks(list(epoch_ticks))  # 固定左子图横轴刻度为整数轮次
    ax1.legend()  # 显示左子图图例
    ax1.grid(True, linestyle="--", alpha=0.5)  # 添加浅色虚线网格方便读取损失数值

    ax2.set_xlabel("Epoch")  # 设置右子图横轴名称为训练轮数
    ax2.set_ylabel("Test Accuracy")  # 设置右子图纵轴名称为测试集准确率
    ax2.set_title(f"{title} (Accuracy)")  # 设置右子图标题
    ax2.set_xticks(list(epoch_ticks))  # 固定右子图横轴刻度为整数轮次
    ax2.legend()  # 显示右子图图例
    ax2.grid(True, linestyle="--", alpha=0.5)  # 添加浅色虚线网格方便读取准确率数值

    plt.tight_layout()  # 自动调整左右双子图间距与边距，防止标题或标签重叠
    plt.savefig(save_path, dpi=120)  # 保存包含损失与准确率双子图的对比结果图
    print(f"\n对比双子图已保存为: {save_path}")  # 打印图片保存确认信息

if __name__ == "__main__":  # 仅当直接运行本脚本时才执行主函数
    main()  # 调用主函数