"""
gen_synth_data.py
=================
ネットワーク不可環境で model_test.py のパイプラインを実証するため、
リアルなOHLCを模した合成データを ../data に生成する。

5カテゴリ全てに銘柄が分散するよう、意図的に異なる相場局面を作る。
"""
import os, numpy as np, pandas as pd
from datetime import datetime, timedelta

DATA_DIR = "../data"
os.makedirs(DATA_DIR, exist_ok=True)

def gen_ohlc(n, kind, seed):
    rng = np.random.RandomState(seed)
    price = 1000 + rng.random()*3000
    o=[];h=[];l=[];c=[]
    for i in range(n):
        # kind に応じてドリフト/ボラを変える
        if kind == "bottom":
            # 前半下落して底でうろつく
            drift = -0.004 if i < n*0.6 else (rng.random()-0.45)*0.01
            vol = 0.015
        elif kind == "uptrend":
            drift = 0.006 + (rng.random()-0.5)*0.01
            vol = 0.018
        elif kind == "downtrend":
            drift = -0.006 + (rng.random()-0.5)*0.01
            vol = 0.018
        elif kind == "top":
            drift = 0.005 if i < n*0.6 else (rng.random()-0.55)*0.01
            vol = 0.015
        else:  # range
            drift = (rng.random()-0.5)*0.004
            vol = 0.006
        op = price
        ret = drift + rng.standard_normal()*vol
        cl = op*np.exp(ret)
        hi = max(op,cl)*(1+abs(rng.standard_normal())*0.004)
        lo = min(op,cl)*(1-abs(rng.standard_normal())*0.004)
        o.append(op);h.append(hi);l.append(lo);c.append(cl)
        price = cl
    return o,h,l,c

def main():
    n = 252  # 1年分
    base_date = datetime(2024,6,1)
    dates = [base_date + timedelta(days=i) for i in range(n)]
    kinds = ["bottom","uptrend","downtrend","top","range"]
    count = 0
    # 各局面51銘柄ずつ = 255
    for k_idx, kind in enumerate(kinds):
        for j in range(51):
            seed = k_idx*100 + j
            o,h,l,c = gen_ohlc(n, kind, seed)
            df = pd.DataFrame({
                "Date": dates, "Open": o, "High": h, "Low": l,
                "Close": c, "Volume": [int(1e6+np.random.random()*5e6) for _ in range(n)]
            })
            code = f"{kind[:2].upper()}{j:03d}"
            df.to_csv(os.path.join(DATA_DIR, f"{code}.csv"), index=False)
            count += 1
    print(f"合成データ生成: {count}銘柄 → {DATA_DIR}")

if __name__ == "__main__":
    main()
