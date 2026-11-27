# -*- coding: utf-8 -*-
"""交易日 T 的特征：只用 T 日 9:00 开盘前能拿到的信息。

时间对齐（北京时间）：
- 国内：截至 T-1 日 15:00 收盘（不含 T 日夜盘，新浪日线无法拆出夜盘，长历史里只能保守地不用）。
- 美盘（S/SM/BO）：取日期严格早于 T 的最近一个美国交易日收盘，即北京 T 日凌晨收盘那一根，开盘前已知。
- 马棕（FCPO）：同样取严格早于 T 的最近交易日。
目标：T 日收盘相对 T-1 收盘（同一合约）的涨跌方向。
"""
import numpy as np
import pandas as pd

from .data import FOREIGN, VARIETIES, foreign_daily, main_continuous

# 每个品种对应的外盘「跟随」规则，用作对照基线
FOLLOW = {"M": "SM", "Y": "BO", "P": "BO"}


def _domestic_feats(d, p):
    """d 为 main_continuous 结果，返回以 T-1 信息构造、对齐到 T 的特征（前缀 p）。"""
    f = pd.DataFrame({"date": d["date"]})
    r = d["ret"]
    c = d["adj_close"]
    lr = np.log1p(r)
    feats = {
        "ret1": r,
        "ret3": lr.rolling(3).sum(),
        "ret5": lr.rolling(5).sum(),
        "ret10": lr.rolling(10).sum(),
        "ret20": lr.rolling(20).sum(),
        "vol20": r.rolling(20).std(),
        "ma20_gap": c / c.rolling(20).mean() - 1,
        "ma60_gap": c / c.rolling(60).mean() - 1,
        "pos20": (c - d["adj_low"].rolling(20).min())
        / (d["adj_high"].rolling(20).max() - d["adj_low"].rolling(20).min()),
        "range1": (d["high"] - d["low"]) / d["close"],
        "close_in_bar": (d["close"] - d["low"]) / (d["high"] - d["low"]).replace(0, np.nan),
        "hold_chg1": d["total_hold"].pct_change(),
        "hold_chg5": d["total_hold"].pct_change(5),
        "vol_ratio": d["volume"] / d["volume"].rolling(20).mean(),
    }
    for k, v in feats.items():
        f[f"{p}_{k}"] = v.shift(1)  # T-1 及以前的信息放到 T 行
    return f


def _foreign_feats(code):
    fd = foreign_daily(code)
    lr = np.log1p(fd["ret"])
    out = pd.DataFrame({
        "fdate": fd["date"],
        f"{code}_ret1": fd["ret"],
        f"{code}_ret5": lr.rolling(5).sum(),
        f"{code}_ma20_gap": fd["close"] / fd["close"].rolling(20).mean() - 1,
    })
    return out


def build_dataset(symbol):
    """返回 (df, feature_cols)。df 含 date, contract, ret(T 日收益), y(1=涨)，以及特征。"""
    base = main_continuous(symbol)
    df = base[["date", "contract", "ret", "close"]].copy()
    df = df.merge(_domestic_feats(base, symbol), on="date")

    # 其他粮油品种的 T-1 信息（油粕联动）
    for other in VARIETIES:
        if other == symbol:
            continue
        o = main_continuous(other)
        of = _domestic_feats(o, other)[["date", f"{other}_ret1", f"{other}_ret5"]]
        df = df.merge(of, on="date", how="left")
    y = main_continuous("Y")[["date", "adj_close"]].rename(columns={"adj_close": "y_c"})
    m = main_continuous("M")[["date", "adj_close"]].rename(columns={"adj_close": "m_c"})
    om = y.merge(m, on="date")
    om["oil_meal"] = om["y_c"] / om["m_c"]
    om["oil_meal_chg5"] = om["oil_meal"].pct_change(5)
    om[["oil_meal", "oil_meal_chg5"]] = om[["oil_meal", "oil_meal_chg5"]].shift(1)
    df = df.merge(om[["date", "oil_meal", "oil_meal_chg5"]], on="date", how="left")

    # 外盘：严格早于 T 的最近一个交易日
    df = df.sort_values("date")
    for code in FOREIGN:
        ff = _foreign_feats(code).sort_values("fdate")
        df = pd.merge_asof(df, ff, left_on="date", right_on="fdate", allow_exact_matches=False)
        # 外盘数据距 T 超过 5 天（长假/停更）视为缺失
        stale = (df["date"] - df["fdate"]).dt.days > 5
        cols = [c for c in ff.columns if c != "fdate"]
        df.loc[stale, cols] = np.nan
        df = df.drop(columns="fdate")

    df["weekday"] = df["date"].dt.weekday
    df["month"] = df["date"].dt.month
    # 距上一交易日的自然日数（节后首日信息积累多）
    df["gap_days"] = df["date"].diff().dt.days

    df["y"] = (df["ret"] > 0).astype(int)
    feat_cols = [c for c in df.columns if c not in ("date", "contract", "ret", "close", "y")]
    df = df.iloc[60:].reset_index(drop=True)  # 丢掉滚动窗口不足的前 60 天
    return df, feat_cols


def next_day_row(symbol, feat_cols):
    """构造「下一交易日」的特征行（用于实盘出信号）：用最新一天收盘后的信息。"""
    base = main_continuous(symbol)
    last = base["date"].iloc[-1]
    nxt = last + pd.offsets.BDay(1)
    ext = pd.concat([base, base.iloc[[-1]].assign(date=nxt, ret=np.nan)], ignore_index=True)
    dom = _domestic_feats(ext, symbol).iloc[[-1]]
    row = dom.copy()
    for other in VARIETIES:
        if other == symbol:
            continue
        o = main_continuous(other)
        o = pd.concat([o, o.iloc[[-1]].assign(date=nxt, ret=np.nan)], ignore_index=True)
        row = row.merge(_domestic_feats(o, other)[["date", f"{other}_ret1", f"{other}_ret5"]], on="date")
    y = main_continuous("Y").set_index("date")["adj_close"]
    m = main_continuous("M").set_index("date")["adj_close"]
    ratio = (y / m).dropna()
    row["oil_meal"] = ratio.iloc[-1]
    row["oil_meal_chg5"] = ratio.iloc[-1] / ratio.iloc[-6] - 1
    fdates = {}
    for code in FOREIGN:
        ff = _foreign_feats(code)
        ff = ff[ff["fdate"] < nxt].iloc[-1]
        fdates[code] = ff["fdate"].date()
        for c in ff.index:
            if c != "fdate":
                row[c] = ff[c]
    row["weekday"] = nxt.weekday()
    row["month"] = nxt.month
    row["gap_days"] = (nxt - last).days
    return nxt, row[feat_cols], fdates
