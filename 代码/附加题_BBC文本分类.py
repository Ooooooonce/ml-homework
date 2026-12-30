# -*- coding: utf-8 -*-
import os
import re
import json
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, "数据")
FIG_DIR = os.path.join(ROOT, "实验结果", "结果图")
TAB_DIR = os.path.join(ROOT, "实验结果", "结果表格")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# 让图里的中文能正常显示
for fname in ["Microsoft YaHei", "SimHei", "SimSun"]:
    if any(fname.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fname]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

CLASSES = ["business", "entertainment", "politics", "sport", "tech"]
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}
MAX_LEN = 200
MAX_VOCAB = 20000
MIN_FREQ = 2


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def build_vocab(texts):
    cnt = Counter()
    for t in texts:
        cnt.update(tokenize(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, c in cnt.most_common(MAX_VOCAB):
        if c >= MIN_FREQ:
            vocab[word] = len(vocab)
    return vocab


def encode(text, vocab, max_len=MAX_LEN):
    ids = [vocab.get(w, 1) for w in tokenize(text)][:max_len]
    ids += [0] * (max_len - len(ids))
    return ids


class TextDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


class TextCNN(nn.Module):
    """词嵌入 + 几个不同大小的卷积 + 最大池化 + 全连接分类"""
    def __init__(self, vocab_size, embed_dim, num_classes, kernel_sizes, num_filters, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.convs = nn.ModuleList([
            nn.Conv1d(embed_dim, num_filters, k, padding=k // 2) for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        emb = self.embedding(x).transpose(1, 2)          # (B, embed_dim, L)
        feats = [torch.relu(conv(emb)).max(dim=2).values for conv in self.convs]
        h = torch.cat(feats, dim=1)
        return self.fc(self.dropout(h))


def train_one_config(cfg, X_tr, y_tr, X_val, y_val, X_te, y_te, vocab_size):
    """按一组参数训练一个 TextCNN，返回训练过程和测试结果"""
    tr_loader = DataLoader(TextDataset(X_tr, y_tr), batch_size=cfg["batch_size"], shuffle=True)
    val_loader = DataLoader(TextDataset(X_val, y_val), batch_size=cfg["batch_size"])
    te_loader = DataLoader(TextDataset(X_te, y_te), batch_size=cfg["batch_size"])

    model = TextCNN(vocab_size, cfg["embed_dim"], len(CLASSES),
                    cfg["kernel_sizes"], cfg["num_filters"], cfg["dropout"])
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_state, patience, wait = 0.0, None, 4, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        tot_loss, tot_correct, tot_n = 0.0, 0, 0
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tot_loss += loss.item() * len(yb)
            tot_correct += (out.argmax(1) == yb).sum().item()
            tot_n += len(yb)
        history["train_loss"].append(tot_loss / tot_n)
        history["train_acc"].append(tot_correct / tot_n)

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb)
                vl += criterion(out, yb).item() * len(yb)
                vc += (out.argmax(1) == yb).sum().item()
                vn += len(yb)
        history["val_loss"].append(vl / vn)
        history["val_acc"].append(vc / vn)
        # 验证集连续几轮没变好就提前停，并保留最好的一组参数
        if history["val_acc"][-1] > best_val:
            best_val = history["val_acc"][-1]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in te_loader:
            preds.extend(model(xb).argmax(1).tolist())
            labels.extend(yb.tolist())
    preds, labels = np.array(preds), np.array(labels)
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "precision_macro": precision_score(labels, preds, average="macro", zero_division=0),
        "recall_macro": recall_score(labels, preds, average="macro", zero_division=0),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        "report": classification_report(labels, preds, target_names=CLASSES, digits=4, zero_division=0),
        "cm": confusion_matrix(labels, preds, labels=list(range(len(CLASSES)))),
        "epochs": len(history["train_acc"]),
        "best_val_acc": best_val,
    }
    return history, metrics


def plot_training(histories, title, filename):
    """画训练和验证的 loss、acc 曲线"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    colors = ["#4C72B0", "#C44E52", "#55A868"]
    for (name, h), c in zip(histories.items(), colors):
        ep = range(1, len(h["train_loss"]) + 1)
        axes[0].plot(ep, h["train_loss"], "-", color=c, label=f"{name} 训练loss")
        axes[0].plot(ep, h["val_loss"], "--", color=c, label=f"{name} 验证loss")
        axes[1].plot(ep, h["train_acc"], "-", color=c, label=f"{name} 训练acc")
        axes[1].plot(ep, h["val_acc"], "--", color=c, label=f"{name} 验证acc")
    axes[0].set_title("损失(loss)变化曲线"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[1].set_title("准确率(acc)变化曲线"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, filename))
    plt.close(fig)


def plot_confusion(cm, title, filename):
    """画混淆矩阵"""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=10)
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, filename))
    plt.close(fig)


def main():
    df = pd.read_csv(os.path.join(DATA_DIR, "BBC新闻文本.csv"))
    df = df.drop_duplicates().reset_index(drop=True)
    texts = df["text"].values
    labels = np.array([CLASS2IDX[c] for c in df["category"].values])
    print(f"去重后 {len(df)} 条，类别分布={dict(Counter(df['category']))}")

    vocab = build_vocab(texts)
    X = np.array([encode(t, vocab) for t in texts])
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, labels, test_size=0.3, stratify=labels, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
    print(f"训练={len(y_tr)} 验证={len(y_val)} 测试={len(y_te)}，词表={len(vocab)}")

    # 一组基础参数，一组调大一些的参数
    configs = {
        "基线模型": dict(embed_dim=64, kernel_sizes=(3, 4, 5), num_filters=50,
                         dropout=0.5, lr=1e-3, weight_decay=1e-4, batch_size=64, epochs=20),
        "优化模型": dict(embed_dim=128, kernel_sizes=(2, 3, 4, 5), num_filters=100,
                         dropout=0.3, lr=2e-3, weight_decay=1e-4, batch_size=32, epochs=20),
    }
    histories, metrics = {}, {}
    for name, cfg in configs.items():
        h, m = train_one_config(cfg, X_tr, y_tr, X_val, y_val, X_te, y_te, len(vocab))
        histories[name], metrics[name] = h, m
        print(f"  {name}: test_acc={m['accuracy']:.4f} F1_macro={m['f1_macro']:.4f} "
              f"best_val={m['best_val_acc']:.4f} epochs={m['epochs']}")

    plot_training(histories, "BBC 文本分类 TextCNN 训练过程（基线 vs 优化）",
                  "附加题_训练曲线.png")

    best_name = max(metrics, key=lambda k: metrics[k]["accuracy"])
    plot_confusion(metrics[best_name]["cm"],
                   f"BBC 五分类混淆矩阵（{best_name}，acc={metrics[best_name]['accuracy']:.4f}）",
                   "附加题_混淆矩阵.png")

    # 保存分类报告和指标表
    with open(os.path.join(TAB_DIR, "附加题_分类报告.txt"), "w", encoding="utf-8") as f:
        for name in metrics:
            f.write(f"===== {name} =====\n{metrics[name]['report']}\n")
    rows = []
    for name, m in metrics.items():
        rows.append({"方案": name, "accuracy": m["accuracy"],
                     "precision_macro": m["precision_macro"],
                     "recall_macro": m["recall_macro"], "f1_macro": m["f1_macro"],
                     "best_val_acc": m["best_val_acc"], "epochs": m["epochs"]})
    pd.DataFrame(rows).to_csv(os.path.join(TAB_DIR, "附加题_性能指标.csv"),
                              index=False, encoding="utf-8-sig")

    summary = {
        "dataset": "BBC 文本（5 类新闻，去重后 2126 条）",
        "method": "PyTorch TextCNN（Embedding + 多尺度 Conv1d + MaxPool + FC）",
        "best_plan": best_name,
        "best_accuracy": float(metrics[best_name]["accuracy"]),
        "best_f1_macro": float(metrics[best_name]["f1_macro"]),
        "baseline_accuracy": float(metrics["基线模型"]["accuracy"]),
        "configs": configs,
        "metrics": {k: {kk: float(vv) for kk, vv in m.items()
                        if isinstance(vv, (int, float, np.floating))}
                    for k, m in metrics.items()},
    }
    with open(os.path.join(TAB_DIR, "附加题_结果汇总.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"附加题跑完了，结果和图片已保存，效果最好的是 {best_name}")


if __name__ == "__main__":
    main()
