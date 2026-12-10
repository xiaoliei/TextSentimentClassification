# 《智能系统》作业2 任务②: RNN vs LSTM 控制变量对比实验与测试损失曲线绘制脚本
# 用法: python compare.py

import time  # 导入时间库，用于打印运行日期和统计各模型训练耗时

import matplotlib  # 导入绘图库主模块
import torch  # 导入 PyTorch 核心库，用于固定随机种子和张量转换
from torch import nn  # 导入神经网络模块，用于定义二分类损失函数
from torch.utils.data import DataLoader, TensorDataset  # 导入数据集包装与按批加载工具

matplotlib.use("Agg")  # 使用无界面后端，保证在终端环境下也能正常保存图片
import matplotlib.pyplot as plt  # 导入 pyplot 接口，用于绘制对比曲线

from text_starter import (  # 从骨架文件导入模型、数据处理与单轮训练函数
    LSTMClassifier,
    RNNClassifier,
    load_imdb,
    pad_or_truncate,
    run_epoch,
)


def main():  # 主函数：在完全相同的超参数与数据下对比 RNN 与 LSTM
    vocab = 10000  # 词表大小，与默认设置保持一致
    maxlen = 200  # 序列最大长度，与默认设置保持一致
    hidden = 64  # 循环层隐藏状态维度，与默认设置保持一致
    epochs = 5  # 训练轮数，与默认设置保持一致
    lr = 2e-3  # Adam 优化器学习率，与默认设置保持一致
    seed = 1093  # 随机种子取学号后 4 位，保证实验可复现
    student_id = "2024611093"  # 学号字符串，打印在输出中供截图核验

    print("学号:", student_id, "日期:", time.strftime("%Y-%m-%d %H:%M"))  # 打印学号与运行时间，作为截图凭证

    xtr, ytr, xte, yte = load_imdb(vocab=vocab, n_train=5000, n_test=2000, seed=seed)  # 读取并按固定种子抽取 IMDB 训练与测试子集
    Xtr = pad_or_truncate(xtr, maxlen)  # 将训练集变长序列统一截断或左补零为 (5000, 200) 张量
    Xte = pad_or_truncate(xte, maxlen)  # 将测试集变长序列统一截断或左补零为 (2000, 200) 张量
    Ytr = torch.tensor(ytr, dtype=torch.float32)  # 将训练集标签转为 float32 张量以匹配二分类损失函数
    Yte = torch.tensor(yte, dtype=torch.float32)  # 将测试集标签转为 float32 张量

    train_loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=64, shuffle=True)  # 封装训练集加载器，批大小 64 与骨架保持一致
    test_loader = DataLoader(TensorDataset(Xte, Yte), batch_size=256, shuffle=False)  # 封装测试集加载器，批大小 256 与骨架保持一致

    results = {}  # 用于存储 RNN 与 LSTM 的训练与测试历史记录
    for name, Model in [("RNN", RNNClassifier), ("LSTM", LSTMClassifier)]:  # 依次在相同条件下训练 RNN 与 LSTM
        torch.manual_seed(seed)  # 每个模型训练前重新固定随机种子，保证参数初始化与批洗牌顺序一致
        model = Model(vocab, hidden=hidden)  # 实例化当前循环神经网络模型
        num_params = sum(p.numel() for p in model.parameters())  # 统计当前模型的可训练总参数量，用于填入对比表
        print(f"\n--- 开始训练 {name} (参数量: {num_params}) ---")  # 打印当前模型名称与总参数量

        loss_fn = nn.BCEWithLogitsLoss()  # 二分类交叉熵损失函数，内置 sigmoid 数值更稳定
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 使用 Adam 优化器更新模型参数

        hist = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}  # 记录每轮训练与测试的损失和准确率
        start_time = time.time()  # 记录当前模型训练开始时间戳
        for epoch in range(epochs):  # 循环训练指定轮数
            train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer)  # 在训练集上执行一轮前向与反向传播更新
            test_loss, test_acc = run_epoch(model, test_loader, loss_fn)  # 在测试集上执行一轮评估，不更新参数
            hist["train_loss"].append(train_loss)  # 保存本轮训练损失
            hist["train_acc"].append(train_acc)  # 保存本轮训练准确率
            hist["test_loss"].append(test_loss)  # 保存本轮测试损失
            hist["test_acc"].append(test_acc)  # 保存本轮测试准确率
            print(f"{name} Epoch {epoch + 1}/{epochs}: train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, test_loss={test_loss:.4f}, test_acc={test_acc:.4f}")  # 打印本轮详细指标

        elapsed_time = time.time() - start_time  # 计算当前模型总训练耗时（秒）
        print(f"{name} 训练完成，总耗时: {elapsed_time:.2f} 秒")  # 打印训练耗时，用于填入对比表
        results[name] = hist  # 将当前模型的指标曲线存入结果字典

    epoch_ticks = range(1, epochs + 1)  # 生成 1 到 epochs 的轮次刻度作为横坐标
    plt.figure(figsize=(8, 4.5))  # 创建对比曲线画布
    plt.plot(epoch_ticks, results["RNN"]["test_loss"], marker="o", label="RNN test_loss")  # 绘制普通 RNN 的测试损失变化曲线
    plt.plot(epoch_ticks, results["LSTM"]["test_loss"], marker="s", label="LSTM test_loss")  # 在同一坐标系中绘制 LSTM 的测试损失变化曲线
    plt.xlabel("Epoch")  # 设置横轴名称为训练轮数
    plt.ylabel("Test BCE Loss")  # 设置纵轴名称为测试集二分类交叉熵损失
    plt.title("IMDB Test Loss Comparison: RNN vs LSTM")  # 设置对比图标题
    plt.xticks(list(epoch_ticks))  # 固定横轴刻度为整数轮次（1~5）
    plt.legend()  # 显示图例以区分 RNN 与 LSTM 两条曲线
    plt.grid(True, linestyle="--", alpha=0.5)  # 添加浅色虚线网格方便读取损失数值
    plt.tight_layout()  # 自动调整边距防止标签被裁切
    plt.savefig("compare_rnn_lstm.png", dpi=120)  # 保存双模型测试损失对比图供报告第 6 节使用
    print("\n对比曲线图已保存为: compare_rnn_lstm.png")  # 打印图片保存确认信息


if __name__ == "__main__":  # 仅当直接运行本脚本时才执行主函数
    main()  # 调用主函数