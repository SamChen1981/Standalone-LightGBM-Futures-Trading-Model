# -*- coding: utf-8 -*-
"""粮油期货「今日方向」LightGBM 走步回测 + 基线对比 + 下一交易日信号。

用法：
    python -m grain_oil.walkforward --symbol M
    python -m grain_oil.walkforward --symbol M --test-start 2021-01-01 --retrain-every 20

走步方式：扩展窗口，每 retrain_every 个交易日重训一次，只用测试日之前的数据训练，
测试日按时间顺序逐段预测，不打乱、不随机切分。
"""
import argparse
import json
import math
import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from .data import VARIETIES
from .features import FOLLOW, build_dataset, next_day_row

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    n_estimators=200,
    num_leaves=15,
    max_depth=4,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    verbose=-1,
    random_state=42,
)


def walk_forward(df, feat_cols, test_start, retrain_every=20, min_train=250):
    test_idx = df.index[df["date"] >= pd.Timestamp(test_start)]
    preds = pd.Series(np.nan, index=df.index)
    imp = pd.Series(0.0, index=feat_cols)
    for s in range(0, len(test_idx), retrain_every):
        block = test_idx[s:s + retrain_every]
        train = df.loc[: block[0] - 1]
        if len(train) < min_train:
            continue
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(train[feat_cols], train["y"])
        preds.loc[block] = model.predict_proba(df.loc[block, feat_cols])[:, 1]
        imp += pd.Series(model.booster_.feature_importance("gain"), index=feat_cols)
    return preds, imp / imp.sum()


def _acc(hit):
    n = len(hit)
    if n == 0:
        return {"n": 0, "acc": None, "ci95": None}
    a = hit.mean()
    half = 1.96 * math.sqrt(a * (1 - a) / n)
    return {"n": int(n), "acc": round(a, 4), "ci95": [round(a - half, 4), round(a + half, 4)]}


def evaluate(df, preds, symbol):
    t = df.loc[preds.notna()].copy()
    t["p"] = preds.dropna()
    t = t[t["ret"] != 0]  # 平收的日子不计方向
    up = t["ret"] > 0
    follow = FOLLOW[symbol]
    rules = {
        "LightGBM": t["p"] > 0.5,
        "总是看涨": pd.Series(True, index=t.index),
        "延续昨日(动量)": t[f"{symbol}_ret1"] > 0,
        "反转昨日": t[f"{symbol}_ret1"] < 0,
        f"跟随外盘 {follow}": t[f"{follow}_ret1"] > 0,
        "跟随美豆 S": t["S_ret1"] > 0,
    }
    res = {"全部测试日": {k: _acc(v == up) for k, v in rules.items()}}

    big = t["ret"].abs() > 0.005
    res["|涨跌|>0.5% 的日子"] = {k: _acc((v == up)[big]) for k, v in rules.items()}

    conf = {}
    for th in (0.55, 0.6, 0.65):
        mask = (t["p"] - 0.5).abs() >= th - 0.5
        r = _acc(((t["p"] > 0.5) == up)[mask])
        r["覆盖率"] = round(mask.mean(), 3)
        conf[f"概率≥{th} 或 ≤{round(1 - th, 2)}"] = r
    res["LightGBM 按置信度"] = conf

    by_year = {}
    for yr, g in t.groupby(t["date"].dt.year):
        u = g["ret"] > 0
        by_year[str(yr)] = {
            "LightGBM": _acc((g["p"] > 0.5) == u)["acc"],
            f"跟随外盘 {follow}": _acc((g[f"{follow}_ret1"] > 0) == u)["acc"],
            "n": len(g),
        }
    res["分年度"] = by_year
    # 模型 vs 最强基线（McNemar：只看两者分歧的日子）
    hits = {k: (v == up) for k, v in rules.items()}
    best = max((k for k in rules if k != "LightGBM"), key=lambda k: hits[k].mean())
    a, b = hits["LightGBM"], hits[best]
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    chi = (abs(n10 - n01) - 1) ** 2 / (n10 + n01) if n10 + n01 else 0.0
    res["模型 vs 最强基线"] = {
        "最强基线": best,
        "模型准确率-基线准确率": round(a.mean() - b.mean(), 4),
        "仅模型对": n10, "仅基线对": n01, "McNemar_chi2": round(chi, 2),
        "差异显著(chi2>3.84)": chi > 3.84,
        "结论": ("模型显著优于基线" if chi > 3.84 and n10 > n01 else
               "基线显著优于模型" if chi > 3.84 else "无显著差异，模型没有带来超出基线的信息"),
    }
    # 注意：目标含 T 日夜盘，而夜盘与美盘同时交易，按 T-1 收盘价成交的收益不可实现，故不报收益。
    return res, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="M", choices=list(VARIETIES))
    ap.add_argument("--test-start", default="2021-01-01")
    ap.add_argument("--retrain-every", type=int, default=20)
    args = ap.parse_args()

    df, feat_cols = build_dataset(args.symbol)
    preds, imp = walk_forward(df, feat_cols, args.test_start, args.retrain_every)
    res, t = evaluate(df, preds, args.symbol)
    res["特征重要性Top10(gain占比)"] = imp.sort_values(ascending=False).head(10).round(3).to_dict()

    # 用全部历史训练，给出下一交易日信号
    model = lgb.LGBMClassifier(**PARAMS).fit(df[feat_cols], df["y"])
    nxt, row, fdates = next_day_row(args.symbol, feat_cols)
    p = float(model.predict_proba(row)[:, 1][0])
    res["下一交易日信号"] = {
        "交易日(按工作日推算)": str(nxt.date()),
        "上涨概率": round(p, 3),
        "倾向": "偏多" if p >= 0.55 else "偏空" if p <= 0.45 else "无明显倾向",
        "所用外盘收盘日": {k: str(v) for k, v in fdates.items()},
        "国内数据截至": str(df["date"].iloc[-1].date()),
    }
    res["说明"] = {
        "品种": f"{args.symbol} {VARIETIES[args.symbol]['name']} 主力（按持仓换月，同合约计算收益）",
        "测试区间": f"{t['date'].min().date()} ~ {t['date'].max().date()}",
        "目标": "T 日收盘相对 T-1 收盘涨跌",
        "信息截止": "T 日 9:00 前；不含 T 日夜盘（长历史无法拆分），夜盘对照见 night_baseline.py",
    }

    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, f"walkforward_{args.symbol}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    t[["date", "contract", "ret", "p"]].to_csv(os.path.join(OUT_DIR, f"preds_{args.symbol}.csv"), index=False)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("结果已写入", path)


if __name__ == "__main__":
    main()
