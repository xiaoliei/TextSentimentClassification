# 《智能系统》作业2 任务②: 控制变量对比实验脚本（支持模型结构对比与序列截断长度对比）
# 用法: python compare.py --exp model --seed 1093 --student-id 2024611093
#       python compare.py --exp maxlen --seed 1093 --student-id 2024611093

import argparse  # 导入命令行参数解析库，便于通过 --exp 切换不同对比实验组
import time  # 导入时间库，用于打印运行日期和统计各组实验训练耗时

import matplotlib  # 导入绘图库主模块
import torch  # 导入 PyTorch 核心库，用于固定随机种子和张量类型转换
from torch import nn  # 导入神经网络模块，用于定义二分类损失函数
from torch.utils.data import DataLoader, TensorDataset  # 导入数据集包装与按批加载工具

matplotlib.use("Agg")  # 使用无界面后端，保证在终端环境下也能正常保存图片
import matplotlib.pyplot as plt  # 导入 pyplot 接口，用于绘制多组测试损失对比曲线

from text_starter import (  # 从骨架脚本导入模型类、数据处理与单轮训练函数
    LSTMClassifier,
    RNNClassifier,
    load_imdb,
    pad_or_truncate,
    run_epoch,
)


def parse_args():  # 解析命令行参数，支持切换实验类型与统一超参数
    p = argparse.ArgumentParser(description="IMDB 情感分类控制变量对比实验")  # 创建命令行参数解析器
    p.add_argument("--exp", choices=["model", "maxlen"], default="model", help="实验组选择: model对比RNN与LSTM, maxlen对比序列长度")  # 指定当前运行的对比实验类型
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
    markers = ["o", "s", "^"]  # 为不同对比曲线准备区分度高的点标记样式
    plt.figure(figsize=(8, 4.5))  # 创建对比曲线画布
    for idx, (label, hist) in enumerate(results.items()):  # 遍历当前实验组的所有配置结果
        plt.plot(epoch_ticks, hist["test_loss"], marker=markers[idx % len(markers)], label=f"{label} test_loss")  # 在同一坐标系中绘制各组的测试损失变化曲线
    plt.xlabel("Epoch")  # 设置横轴名称为训练轮数
    plt.ylabel("Test BCE Loss")  # 设置纵轴名称为测试集二分类交叉熵损失
    plt.title(title)  # 设置图表标题
    plt.xticks(list(epoch_ticks))  # 固定横轴刻度为整数轮次
    plt.legend()  # 显示图例以区分不同实验组
    plt.grid(True, linestyle="--", alpha=0.5)  # 添加浅色虚线网格方便读取损失数值
    plt.tight_layout()  # 自动调整边距防止标签被裁切
    plt.savefig(save_path, dpi=120)  # 保存对比曲线图供实验报告第 6 节使用
    print(f"\n对比曲线图已保存为: {save_path}")  # 打印图片保存确认信息


if __name__ == "__main__":  # 仅当直接运行本脚本时才执行主函数
    main()  # 调用主函数