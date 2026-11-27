# -*- coding: utf-8 -*-
"""夜盘 / 日盘拆分对照（只覆盖新浪分钟线能取到的最近约 8 个月）。

9:00 开盘前，T 日夜盘（T-1 晚 21:00-23:00）已经走完。真正需要预测的是
「日盘（9:00-15:00）相对夜盘收盘」的方向。本脚本在同一批日子上比较：
- 夜盘方向 → 日盘方向（延续）
- 夜盘方向 → 全天方向（全天含夜盘，天然相关，仅作参考）
- 跟随美盘（严格早于 T 的最近收盘）→ 日盘方向
- LightGBM 走步预测（walkforward.py 输出的 preds_*.csv）→ 日盘方向 / 全天方向

用法：python -m grain_oil.night_baseline --symbol M
换月日剔除（分钟连续合约在换月日跨合约）。
"""
import argparse
import json
import os

import pandas as pd

from .data import foreign_daily, main_continuous, minute_bars
from .features import FOLLOW
from .walkforward import OUT_DIR, _acc


def split_sessions(bars, trading_days):
    """60 分钟线 → 每个交易日的 夜盘收盘 / 日盘收盘 / 前日日盘收盘。"""
    b = bars.copy()
    night = b[b["datetime"].dt.hour >= 21]
    day = b[(b["datetime"].dt.hour >= 9) & (b["datetime"].dt.hour <= 15)]
    day_close = day.groupby(day["datetime"].dt.normalize())["close"].last()
    days = pd.DatetimeIndex(trading_days).sort_values()
    # 夜盘归属：其后第一个交易日
    nd = night["datetime"].dt.normalize()
    pos = days.searchsorted(nd, side="right")
    ok = pos < len(days)
    night = night[ok].assign(td=days[pos[ok]])
    night_close = night.groupby("td")["close"].last()
    out = pd.DataFrame({"day_close": day_close})
    out["prev_day_close"] = out["day_close"].shift(1)
    out["night_close"] = night_close
    out = out.dropna()
    out["night_ret"] = out["night_close"] / out["prev_day_close"] - 1
    out["day_ret"] = out["day_close"] / out["night_close"] - 1
    out["full_ret"] = out["day_close"] / out["prev_day_close"] - 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="M")
    args = ap.parse_args()
    s = args.symbol

    cont = main_continuous(s)
    # 新浪分钟连续合约与本项目主力的换月日可能不同，换月日前后各一天都剔除
    sw = cont.index[cont["contract"] != cont["contract"].shift()]
    roll_days = set(cont.loc[[i + k for i in sw for k in (-1, 0, 1) if 0 <= i + k < len(cont)], "date"])
    bars = minute_bars(f"{s}0", "60")
    sess = split_sessions(bars, cont["date"])
    sess = sess[~sess.index.isin(roll_days)]
    sess = sess[(sess["day_ret"] != 0) & (sess["night_ret"] != 0)]

    follow = FOLLOW[s]
    fd = foreign_daily(follow)[["date", "ret"]].rename(columns={"date": "fdate", "ret": "f_ret"})
    sv = foreign_daily("S")[["date", "ret"]].rename(columns={"date": "sdate", "ret": "s_ret"})
    x = sess.reset_index(names="date").sort_values("date")
    x = pd.merge_asof(x, fd, left_on="date", right_on="fdate", allow_exact_matches=False)
    x = pd.merge_asof(x, sv, left_on="date", right_on="sdate", allow_exact_matches=False)

    preds_path = os.path.join(OUT_DIR, f"preds_{s}.csv")
    if os.path.exists(preds_path):
        p = pd.read_csv(preds_path, parse_dates=["date"])[["date", "p"]]
        x = x.merge(p, on="date", how="left")

    day_up, full_up, night_up = x["day_ret"] > 0, x["full_ret"] > 0, x["night_ret"] > 0
    res = {
        "样本": f"{x['date'].min().date()} ~ {x['date'].max().date()}，{len(x)} 个交易日（已剔除换月日）",
        "预测日盘方向(9:00 后才发生，可交易)": {
            "夜盘延续": _acc(night_up == day_up),
            "夜盘反转": _acc(night_up != day_up),
            f"跟随外盘 {follow}": _acc((x["f_ret"] > 0) == day_up),
            "跟随美豆 S": _acc((x["s_ret"] > 0) == day_up),
            "总是看涨": _acc(day_up),
        },
        "预测全天方向(含已发生的夜盘，仅参考)": {
            "夜盘方向": _acc(night_up == full_up),
            "跟随美豆 S": _acc((x["s_ret"] > 0) == full_up),
        },
        "夜盘与日盘涨跌幅相关系数": round(x["night_ret"].corr(x["day_ret"]), 3),
        "日盘涨跌幅标准差": round(x["day_ret"].std(), 4),
        "夜盘涨跌幅标准差": round(x["night_ret"].std(), 4),
    }
    if "p" in x:
        m = x["p"].notna()
        res["预测日盘方向(9:00 后才发生，可交易)"]["LightGBM(全天目标训练)"] = _acc(((x["p"] > 0.5) == day_up)[m])
        res["预测全天方向(含已发生的夜盘，仅参考)"]["LightGBM"] = _acc(((x["p"] > 0.5) == full_up)[m])

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"night_baseline_{s}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
