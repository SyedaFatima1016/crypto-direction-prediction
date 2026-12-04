import numpy as np
import pandas as pd


def make_features(df):
    c = df["Close"]
    f = pd.DataFrame(index=df.index)
    f["ret_1"] = c.pct_change()
    for l in (1, 2, 3):
        f[f"ret_lag{l}"] = f["ret_1"].shift(l)
    f["ret_5"] = c.pct_change(5)
    f["ret_10"] = c.pct_change(10)
    f["sma_ratio_10"] = c / c.rolling(10).mean()
    f["sma_ratio_30"] = c / c.rolling(30).mean()
    f["vol_10"] = f["ret_1"].rolling(10).std()
    f["vol_chg"] = df["Volume"].pct_change()
    f["hl_range"] = (df["High"] - df["Low"]) / c
    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f["rsi_14"] = 100 - 100 / (1 + gain / loss)
    return f.replace([np.inf, -np.inf], np.nan)
