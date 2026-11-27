# -*- coding: utf-8 -*-
"""粮油期货日线数据：按合约拼接主力连续（无换月跳空），外盘日线。

数据源：AKShare（新浪）。
- 国内：futures_zh_daily_sina 取单个合约日线（2018 年起的到期合约也能取到），
  按「前一交易日持仓最大」选主力，只向更远月切换；当日收益始终在同一合约内计算，
  避免 M0 这类连续合约在换月日出现假涨跌。
- 外盘：futures_foreign_hist_sina（S 美豆、SM 美豆粕、BO 美豆油、FCPO 马棕）。
  新浪外盘日期为交易所当地交易日。

缓存：grain_oil/data_cache/*.csv；已到期合约只取一次，未到期合约每天刷新。
"""
import datetime as dt
import os
import time

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_cache")

# 品种 → 主力月份（大商所粮油主力集中在 1/5/9 月）
VARIETIES = {
    "M": {"name": "豆粕", "months": ["01", "05", "09"]},
    "Y": {"name": "豆油", "months": ["01", "05", "09"]},
    "P": {"name": "棕榈油", "months": ["01", "05", "09"]},
}
FOREIGN = {"S": "美豆", "SM": "美豆粕", "BO": "美豆油", "FCPO": "马棕"}
START_YEAR = 2018


def _ak():
    import akshare as ak  # 延迟导入，单测/读缓存时不需要网络
    return ak


def _cache(name):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, name + ".csv")


def _fresh(path, today):
    return os.path.exists(path) and dt.date.fromtimestamp(os.path.getmtime(path)) == today


def contract_daily(code, expiry, refresh=False):
    """单个合约日线。expiry 为合约到期月份(date)，已过期一个月以上的合约永久使用缓存。"""
    path = _cache(code)
    today = dt.date.today()
    expired = expiry < (today.replace(day=1) - dt.timedelta(days=1)).replace(day=1)
    if os.path.exists(path) and not refresh and (expired or _fresh(path, today)):
        df = pd.read_csv(path, parse_dates=["date"])
        return df if len(df) else None
    try:
        df = _ak().futures_zh_daily_sina(symbol=code)
    except Exception:  # 新浪对不存在的合约会抛 KeyError
        df = pd.DataFrame(columns=["date"])
    time.sleep(0.3)
    df.to_csv(path, index=False)
    if not len(df):
        return None
    df["date"] = pd.to_datetime(df["date"])
    return df


def contract_list(symbol, today=None):
    today = today or dt.date.today()
    out = []
    for year in range(START_YEAR, today.year + 2):
        for mm in VARIETIES[symbol]["months"]:
            expiry = dt.date(year, int(mm), 1)
            if expiry > today + dt.timedelta(days=400):
                continue
            out.append((f"{symbol}{year % 100:02d}{mm}", expiry))
    return out


def main_continuous(symbol, refresh=False):
    """主力连续日线。

    返回列：date, contract, open, high, low, close, volume, hold, ret,
    total_hold（全部主力月合约持仓之和）, adj_open/high/low/close（按收益率后复权）。
    ret = 当日收盘 / 同一合约前一日收盘 - 1。
    """
    frames = []
    for code, expiry in contract_list(symbol):
        df = contract_daily(code, expiry, refresh=refresh)
        if df is None:
            continue
        df = df[["date", "open", "high", "low", "close", "volume", "hold"]].copy()
        df["contract"] = code
        df["expiry"] = pd.Timestamp(expiry)
        frames.append(df)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel[panel["close"] > 0]
    hold = panel.pivot_table(index="date", columns="contract", values="hold", aggfunc="last")
    close = panel.pivot_table(index="date", columns="contract", values="close", aggfunc="last")
    expiry = panel.groupby("contract")["expiry"].first()
    dates = hold.index.sort_values()

    rows = []
    cur = None
    for i, d in enumerate(dates):
        if i == 0:
            continue
        prev = dates[i - 1]
        avail = close.loc[d].dropna().index.intersection(close.loc[prev].dropna().index)
        if len(avail) == 0:
            continue
        h_prev = hold.loc[prev, avail].fillna(0)
        cand = h_prev.idxmax()
        if cur is None or cur not in avail:
            # 首日或当前合约已到期：取前一日持仓最大且不早于当前合约的
            if cur is not None:
                later = [c for c in avail if expiry[c] >= expiry[cur]]
                if later:
                    cand = h_prev[later].idxmax()
            cur = cand
        elif expiry[cand] > expiry[cur] and h_prev[cand] > h_prev[cur]:
            cur = cand  # 只向远月切换
        rows.append((d, cur, close.loc[d, cur] / close.loc[prev, cur] - 1))

    sel = pd.DataFrame(rows, columns=["date", "contract", "ret"])
    out = sel.merge(panel.drop(columns="expiry"), on=["date", "contract"], how="left")
    tot = panel.groupby("date")["hold"].sum().rename("total_hold")
    out = out.merge(tot, left_on="date", right_index=True, how="left")
    out = out.sort_values("date").reset_index(drop=True)
    # 后复权：最新一日与真实价格一致
    idx = (1 + out["ret"]).cumprod()
    scale = out["close"].iloc[-1] / idx.iloc[-1]
    out["adj_close"] = idx * scale
    k = out["adj_close"] / out["close"]
    for c in ["open", "high", "low"]:
        out["adj_" + c] = out[c] * k
    return out


def foreign_daily(symbol, refresh=False):
    path = _cache("foreign_" + symbol)
    if os.path.exists(path) and not refresh and _fresh(path, dt.date.today()):
        df = pd.read_csv(path, parse_dates=["date"])
    else:
        df = _ak().futures_foreign_hist_sina(symbol=symbol)
        time.sleep(0.3)
        df.to_csv(path, index=False)
        df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "open", "high", "low", "close"]].sort_values("date")
    df = df[df["close"] > 0].drop_duplicates("date", keep="last").reset_index(drop=True)
    df["ret"] = df["close"].pct_change()
    return df


def minute_bars(symbol="M0", period="60"):
    """新浪分钟线（约最近 1000 根），用于夜盘/日盘拆分。"""
    df = _ak().futures_zh_min_sina(symbol=symbol, period=period)
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df.sort_values("datetime").reset_index(drop=True)


if __name__ == "__main__":
    for s in VARIETIES:
        d = main_continuous(s)
        sw = (d["contract"] != d["contract"].shift()).sum()
        print(s, len(d), d["date"].min().date(), d["date"].max().date(), "换月次数", sw,
              "最大单日涨跌", round(d["ret"].abs().max() * 100, 2), "%")
    for s in FOREIGN:
        f = foreign_daily(s)
        print(s, len(f), f["date"].min().date(), f["date"].max().date())
