# -*- coding: utf-8 -*-
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import learning_curve, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
    adjusted_rand_score, normalized_mutual_info_score, silhouette_score,
)
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# 文件夹路径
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


def load_data():
    """读入数据：每行第一列是类别，后面 140 列是特征"""
    train = np.loadtxt(os.path.join(DATA_DIR, "ECG5000训练集.txt"))
    test = np.loadtxt(os.path.join(DATA_DIR, "ECG5000测试集.txt"))
    X_train, y_train = train[:, 1:], train[:, 0].astype(int)
    X_test, y_test = test[:, 1:], test[:, 0].astype(int)
    return X_train, y_train, X_test, y_test


def build_supervised_models():
    """建立几个常用的有监督分类模型"""
    return {
        "逻辑回归(LR)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
        ]),
        "支持向量机(SVM)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10, gamma="scale", random_state=RANDOM_STATE)),
        ]),
        "随机森林(RF)": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "梯度提升(GBDT)": GradientBoostingClassifier(
            n_estimators=150, random_state=RANDOM_STATE),
        "K近邻(KNN)": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "决策树(DT)": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
        "朴素贝叶斯(NB)": GaussianNB(),
    }


def evaluate_model(model, X_train, y_train, X_test, y_test):
    """训练一个模型，并在测试集上算各项指标"""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "report": classification_report(y_test, y_pred, digits=4, zero_division=0),
        "cm": confusion_matrix(y_test, y_pred, labels=[1, 2, 3, 4, 5]),
        "y_pred": y_pred,
    }


def unsupervised_compare(X_train, y_train, X_test, y_test, n_clusters=5):
    """用 KMeans 聚类做对比，把簇和真实类别对应上再算准确率"""
    scaler = StandardScaler().fit(X_train)
    Xs_train, Xs_test = scaler.transform(X_train), scaler.transform(X_test)
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=20)
    clu = km.fit_predict(Xs_train)
    # 统计每个真实类别的样本都落到了哪个簇里
    mat = np.zeros((5, 5), dtype=int)
    for yt, yc in zip(y_train, clu):
        mat[yt - 1, yc % 5] += 1
    row_ind, col_ind = linear_sum_assignment(-mat)
    # 每个簇对应到哪个类别
    cluster_to_label = {c: r + 1 for r, c in zip(row_ind, col_ind)}
    clu_test = km.predict(Xs_test)
    y_pred_mapped = np.array([cluster_to_label.get(c % 5, 1) for c in clu_test])
    return {
        "accuracy_mapped": accuracy_score(y_test, y_pred_mapped),
        "ARI": adjusted_rand_score(y_test, clu_test),
        "NMI": normalized_mutual_info_score(y_test, clu_test),
        "silhouette": silhouette_score(Xs_test, clu_test),
        "cm": confusion_matrix(y_test, y_pred_mapped, labels=[1, 2, 3, 4, 5]),
        "report": classification_report(y_test, y_pred_mapped, digits=4, zero_division=0),
    }


def plot_learning_curves(models, X_train, y_train):
    """画各模型训练准确率和交叉验证准确率随样本数变化的曲线"""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_sizes = np.linspace(0.1, 1.0, 10)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    axes = axes.ravel()
    for ax, (name, model) in zip(axes, models.items()):
        ts, train_sc, cv_sc = learning_curve(
            model, X_train, y_train, train_sizes=train_sizes, cv=cv,
            scoring="accuracy", n_jobs=-1, random_state=RANDOM_STATE)
        ax.plot(ts, train_sc.mean(axis=1), "o-", label="训练准确率")
        ax.plot(ts, cv_sc.mean(axis=1), "s-", label="交叉验证准确率")
        ax.fill_between(ts, cv_sc.mean(axis=1) - cv_sc.std(axis=1),
                        cv_sc.mean(axis=1) + cv_sc.std(axis=1), alpha=0.15)
        ax.set_title(name)
        ax.set_xlabel("训练样本数")
        ax.set_ylabel("准确率")
        ax.set_ylim(0.5, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    for j in range(len(models), len(axes)):
        axes[j].axis("off")
    fig.suptitle("各分类模型训练 / 交叉验证准确率变化曲线", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(FIG_DIR, "基础题_学习曲线.png"))
    plt.close(fig)


def plot_confusion_matrices(results, best_name, unsup):
    """画混淆矩阵：最好的有监督模型和 KMeans 放一起对比"""
    labels = [1, 2, 3, 4, 5]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    im = axes[0].imshow(results[best_name]["cm"], cmap="Blues")
    axes[0].set_title(f"最优有监督模型：{best_name}", fontsize=12)
    for i in range(5):
        for j in range(5):
            axes[0].text(j, i, results[best_name]["cm"][i, j], ha="center", va="center",
                         color="white" if results[best_name]["cm"][i, j] > 200 else "black", fontsize=9)
    axes[0].set_xticks(range(5)); axes[0].set_yticks(range(5))
    axes[0].set_xticklabels(labels); axes[0].set_yticklabels(labels)
    axes[0].set_xlabel("预测类别"); axes[0].set_ylabel("真实类别")
    fig.colorbar(im, ax=axes[0], fraction=0.046)

    im2 = axes[1].imshow(unsup["cm"], cmap="Oranges")
    axes[1].set_title(f"无监督对比：KMeans（映射后 acc={unsup['accuracy_mapped']:.3f}）", fontsize=12)
    for i in range(5):
        for j in range(5):
            axes[1].text(j, i, unsup["cm"][i, j], ha="center", va="center",
                         color="white" if unsup["cm"][i, j] > 200 else "black", fontsize=9)
    axes[1].set_xticks(range(5)); axes[1].set_yticks(range(5))
    axes[1].set_xticklabels(labels); axes[1].set_yticklabels(labels)
    axes[1].set_xlabel("预测类别"); axes[1].set_ylabel("真实类别")
    fig.colorbar(im2, ax=axes[1], fraction=0.046)
    fig.suptitle("ECG5000 多分类混淆矩阵对比", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, "基础题_混淆矩阵.png"))
    plt.close(fig)


def plot_metric_compare(df, unsup):
    """画各方法指标对比的柱状图"""
    plot_df = df.set_index("方法")
    ax = plot_df[["accuracy", "precision_macro", "recall_macro", "f1_macro"]].plot(
        kind="bar", figsize=(12, 5.5), width=0.8)
    ax.axhline(unsup["accuracy_mapped"], color="red", linestyle="--", linewidth=1.5,
               label=f"KMeans(无监督) 映射准确率={unsup['accuracy_mapped']:.3f}")
    ax.set_title("各机器学习方法分类性能指标对比", fontsize=14, fontweight="bold")
    ax.set_ylabel("指标值"); ax.set_xlabel("方法")
    ax.set_ylim(0, 1.05); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "基础题_各方法指标对比.png"))
    plt.close()


def _param_grid_for(clf):
    """按分类器类型给出要试的参数"""
    if isinstance(clf, KNeighborsClassifier):
        return {"n_neighbors": [1, 3, 5, 7, 9], "weights": ["uniform", "distance"]}
    if isinstance(clf, SVC):
        return {"C": [1, 10, 50, 100], "gamma": ["scale", 0.01, 0.05]}
    if isinstance(clf, LogisticRegression):
        return {"C": [0.1, 1, 10, 100]}
    if isinstance(clf, RandomForestClassifier):
        return {"n_estimators": [100, 300], "max_depth": [6, 12, None]}
    if isinstance(clf, GradientBoostingClassifier):
        return {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1]}
    if isinstance(clf, DecisionTreeClassifier):
        return {"max_depth": [5, 10, 20, None]}
    return {}


def _wrap_pipeline(clf, scaler=True, reduce=None, k=None):
    """把标准化、降维（或特征选择）和分类器串成一条流水线"""
    from sklearn.base import clone
    steps = []
    if scaler:
        steps.append(("scaler", StandardScaler()))
    if reduce == "pca":
        steps.append(("reduce", PCA(n_components=k)))
    elif reduce == "sel":
        steps.append(("reduce", SelectKBest(f_classif, k=k)))
    steps.append(("clf", clone(clf)))
    return Pipeline(steps)


def optimize_best(best_name, best_model, X_train, y_train, X_test, y_test):
    """对最好的模型试 PCA 降维、特征选择和调参，比较优化前后的效果"""
    from sklearn.base import clone
    base_clf = clone(best_model)
    if hasattr(base_clf, "steps"):
        base_clf = clone(base_clf.steps[-1][1])
    baseline = accuracy_score(y_test, best_model.predict(X_test))
    records = [{"方案": "优化前(基线)", "维度": X_train.shape[1], "准确率": baseline}]

    # 1）试 PCA 降维
    pca_accs = {}
    for k in [10, 20, 30, 50, 80, 120]:
        pipe = _wrap_pipeline(base_clf, reduce="pca", k=k)
        pipe.fit(X_train, y_train)
        pca_accs[k] = accuracy_score(y_test, pipe.predict(X_test))
        records.append({"方案": f"PCA降维(k={k})", "维度": k, "准确率": pca_accs[k]})

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(list(pca_accs.keys()), list(pca_accs.values()), "o-", linewidth=2)
    ax.axhline(baseline, color="red", linestyle="--", label=f"基线准确率={baseline:.4f}")
    ax.set_xlabel("PCA 主成分数"); ax.set_ylabel("测试集准确率")
    ax.set_title("PCA 降维对最优模型准确率的影响")
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "基础题_PCA降维曲线.png"))
    plt.close(fig)

    # 2）试特征选择
    for k in [30, 60, 100]:
        pipe = _wrap_pipeline(base_clf, reduce="sel", k=k)
        pipe.fit(X_train, y_train)
        records.append({"方案": f"特征选择(k={k})", "维度": k,
                        "准确率": accuracy_score(y_test, pipe.predict(X_test))})

    # 3）试网格调参（全维度，以及效果最好的 PCA 维度）
    grid = _param_grid_for(base_clf)
    prefix = "clf__"
    if grid:
        gs = GridSearchCV(_wrap_pipeline(base_clf), {prefix + k: v for k, v in grid.items()},
                          cv=5, n_jobs=-1, scoring="accuracy")
        gs.fit(X_train, y_train)
        records.append({"方案": f"网格调参({len(grid)}组)", "维度": X_train.shape[1],
                        "准确率": accuracy_score(y_test, gs.predict(X_test))})
        # 4）降维之后再调参
        best_k = max(pca_accs, key=pca_accs.get)
        gs2 = GridSearchCV(_wrap_pipeline(base_clf, reduce="pca", k=best_k),
                           {prefix + k: v for k, v in grid.items()},
                           cv=5, n_jobs=-1, scoring="accuracy")
        gs2.fit(X_train, y_train)
        records.append({"方案": f"PCA(k={best_k})+调参", "维度": best_k,
                        "准确率": accuracy_score(y_test, gs2.predict(X_test))})

    opt_df = pd.DataFrame(records).sort_values("准确率", ascending=False)
    opt_df.to_csv(os.path.join(TAB_DIR, "基础题_优化方案对比.csv"), index=False, encoding="utf-8-sig")

    show = opt_df.head(8).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(show["方案"].astype(str), show["准确率"], color="#4C72B0")
    for b, v in zip(bars, show["准确率"]):
        ax.text(v + 0.0005, b.get_y() + b.get_height() / 2, f"{v:.4f}", va="center", fontsize=9)
    ax.axvline(baseline, color="red", linestyle="--", linewidth=1.2, label=f"优化前基线={baseline:.4f}")
    ax.set_xlim(max(0.5, show["准确率"].min() - 0.03), 1.0)
    ax.set_xlabel("测试集准确率"); ax.set_title(f"{best_name} 优化前后方案对比")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "基础题_优化对比.png"))
    plt.close(fig)
    return opt_df


def main():
    X_train, y_train, X_test, y_test = load_data()
    print(f"训练集 {X_train.shape}，测试集 {X_test.shape}，类别 {np.unique(y_train)}")

    models = build_supervised_models()
    results = {}
    rows = []
    for name, model in models.items():
        r = evaluate_model(model, X_train, y_train, X_test, y_test)
        results[name] = r
        rows.append({k: v for k, v in r.items() if k not in ("report", "cm", "y_pred")} | {"方法": name})
        print(f"  {name:16s} acc={r['accuracy']:.4f}  F1_macro={r['f1_macro']:.4f}")
    df = pd.DataFrame(rows)
    df = df[["方法"] + [c for c in df.columns if c != "方法"]]
    df.to_csv(os.path.join(TAB_DIR, "基础题_性能指标.csv"), index=False, encoding="utf-8-sig")

    best_name = max(results, key=lambda k: results[k]["accuracy"])
    print(f"效果最好的有监督方法：{best_name}，acc={results[best_name]['accuracy']:.4f}")

    unsup = unsupervised_compare(X_train, y_train, X_test, y_test)
    print(f"无监督 KMeans：映射acc={unsup['accuracy_mapped']:.4f} ARI={unsup['ARI']:.4f} 轮廓={unsup['silhouette']:.4f}")

    # 保存分类报告
    with open(os.path.join(TAB_DIR, "基础题_分类报告.txt"), "w", encoding="utf-8") as f:
        for name in results:
            f.write(f"===== {name} =====\n{results[name]['report']}\n")
        f.write(f"===== 无监督 KMeans(映射后) =====\n{unsup['report']}\n")

    plot_learning_curves(models, X_train, y_train)
    plot_confusion_matrices(results, best_name, unsup)
    plot_metric_compare(df, unsup)
    opt_df = optimize_best(best_name, models[best_name], X_train, y_train, X_test, y_test)

    summary = {
        "best_model": best_name,
        "best_accuracy": float(results[best_name]["accuracy"]),
        "unsupervised_accuracy": float(unsup["accuracy_mapped"]),
        "unsupervised_ARI": float(unsup["ARI"]),
        "unsupervised_silhouette": float(unsup["silhouette"]),
        "metrics": {k: {kk: float(vv) for kk, vv in r.items() if isinstance(vv, (int, float, np.floating))}
                    for k, r in results.items()},
        "best_optimized_accuracy": float(opt_df.iloc[0]["准确率"]),
        "best_optimized_plan": str(opt_df.iloc[0]["方案"]),
    }
    with open(os.path.join(TAB_DIR, "基础题_结果汇总.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("基础题跑完了，结果和图片已保存")


if __name__ == "__main__":
    main()
