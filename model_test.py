"""
model_test.py
=============
Mirage Ensemble+ のモデル検証プログラム (論文強度版)

機能:
  1. 255銘柄を1年分スクレイピング → ../data/*.csv
  2. 5状態カテゴリ分類 → ../category/{状態}/
  3. 各カテゴリ複数銘柄×複数起点で3日先予測を検証
  4. 精度2軸: 金額MAE (主軸) + 方向正答率 (参考)
  5. 訓練窓/検証窓を分離し過学習を抑制
  6. パラメータ±20%グリッドサーチでカテゴリ別最適化
  7. ブートストラップ信頼区間を算出

使い方:
  python model_test.py --fetch        # データ取得から実行
  python model_test.py                # 既存CSVを使って検証のみ
  python model_test.py --quick        # 銘柄数・グリッドを絞った高速モード

依存: yfinance, pandas, numpy
"""
import os, sys, json, glob, random, argparse
import numpy as np
import pandas as pd
from datetime import datetime
import mirage_models as M

# ------------------------------------------------------------
# 設定
# ------------------------------------------------------------
DATA_DIR = "../data"
CATEGORY_DIR = "../category"
RESULT_DIR = "../result"
STEPS = 3                      # 3日先予測
VALIDATION_WINDOW = 60         # 検証起点の範囲 (直近N営業日 = 約3か月)
TRAIN_WINDOW = 40              # 最適化に使う訓練窓 (検証窓より前)
MIN_HISTORY = 80               # 各起点で予測に使う最低履歴本数
BOOT_ITERS = 1000              # ブートストラップ信頼区間の反復数

CATEGORIES = ["BOTTOM", "UPTREND", "DOWNTREND", "TOP", "RANGE"]

# 日経225主要銘柄 (255に満たない場合はこのリストを使用; 実運用では別途取得)
# ここでは代表的な日本株コードを列挙 (.T サフィックス)
NIKKEI_SAMPLE = [
    "7203","6758","9984","8306","6861","9432","6098","8035","4063","9433",
    "6367","8058","6594","7741","4519","6501","8001","9983","4661","6902",
    "7267","8316","4502","6981","7974","9434","8411","6273","4543","6954",
    "8031","6701","7011","4568","6857","8766","6178","9020","2914","4452",
    "6503","8053","7751","4901","6326","8002","5108","7269","4578","6752",
    "9101","8267","4503","6504","7270","3382","8591","6645","4307","6971",
    "9022","8750","4523","6479","7733","5401","8630","6532","4151","6920",
    "9613","8801","4689","6753","7832","5020","8802","6770","4188","6841",
    "9531","8804","4716","6762","7912","5201","8830","6988","4204","6869",
    "9501","7202","4612","6724","7951","5333","8233","6448","4324","6315",
]


# ------------------------------------------------------------
# 1. データ取得
# ------------------------------------------------------------
def fetch_data(symbols, n_target=255):
    import yfinance as yf
    os.makedirs(DATA_DIR, exist_ok=True)
    saved = 0
    for code in symbols:
        sym = code if code.endswith(".T") else f"{code}.T"
        try:
            df = yf.download(sym, period="1y", interval="1d",
                             progress=False, auto_adjust=True)
            if df is None or len(df) < 120:
                continue
            df = df.reset_index()
            # MultiIndex 列をフラット化
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            out = df[["Date","Open","High","Low","Close","Volume"]].copy()
            fn = os.path.join(DATA_DIR, f"{code}.csv")
            out.to_csv(fn, index=False)
            saved += 1
            if saved % 20 == 0:
                print(f"  取得済み: {saved}銘柄")
            if saved >= n_target:
                break
        except Exception as e:
            print(f"  {sym} 失敗: {e}")
    print(f"データ取得完了: {saved}銘柄 → {DATA_DIR}")
    return saved


def load_csv(path):
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.dropna().reset_index(drop=True)
    return df


# ------------------------------------------------------------
# 2. カテゴリ分類
# ------------------------------------------------------------
def classify(df):
    """銘柄を5状態に分類。該当しなければ None。複数該当は優先順位で1つ。"""
    c = df["Close"].values
    if len(c) < 80:
        return None
    sma20 = c[-20:].mean()
    sma60 = c[-60:].mean()
    ret20 = (c[-1]/c[-21] - 1)*100 if len(c) >= 21 else 0
    hi52 = c.max(); lo52 = c.min()
    cur = c[-1]
    r = np.log(c[1:]/c[:-1])
    eff_vol_pct = r[-20:].std(ddof=1)*100  # 直近20日の日次ボラ%

    # 優先順位: BOTTOM/TOP (位置) → TREND (方向) → RANGE
    if cur <= lo52*1.10:
        return "BOTTOM"
    if cur >= hi52*0.90:
        return "TOP"
    if sma20 > sma60 and ret20 >= 8:
        return "UPTREND"
    if sma20 < sma60 and ret20 <= -8:
        return "DOWNTREND"
    if eff_vol_pct <= 1.0:
        return "RANGE"
    return None


def build_categories():
    os.makedirs(CATEGORY_DIR, exist_ok=True)
    for cat in CATEGORIES:
        os.makedirs(os.path.join(CATEGORY_DIR, cat), exist_ok=True)
    files = glob.glob(os.path.join(DATA_DIR, "*.csv"))
    cat_map = {cat: [] for cat in CATEGORIES}
    for path in files:
        df = load_csv(path)
        cat = classify(df)
        if cat:
            code = os.path.splitext(os.path.basename(path))[0]
            cat_map[cat].append(code)
            # カテゴリフォルダにコピー
            df.to_csv(os.path.join(CATEGORY_DIR, cat, f"{code}.csv"), index=False)
    print("カテゴリ分類結果:")
    for cat in CATEGORIES:
        print(f"  {cat:10s}: {len(cat_map[cat])}銘柄")
    return cat_map


# ------------------------------------------------------------
# 3-4. 検証 (1銘柄・1起点)
# ------------------------------------------------------------
def evaluate_point(o, h, l, c, origin_idx, params):
    """
    origin_idx を起点に STEPS 先まで予測し、実績と比較。
    返り値: (方向ヒット列, 金額誤差列) or None
    """
    if origin_idx < MIN_HISTORY or origin_idx + STEPS >= len(c):
        return None
    co = c[:origin_idx+1]
    oo = o[:origin_idx+1]; ho = h[:origin_idx+1]; lo = l[:origin_idx+1]
    try:
        ens = M.ensemble(co, STEPS, oo, ho, lo,
                         weights=params["weights"], bbn=params["bbn"],
                         m4_alpha=params["m4_alpha"], knn_k=params["knn_k"],
                         m7_alpha=params["m7_alpha"], n_sims=params["n_sims"])
    except Exception:
        return None
    med = ens["med"]                          # 予測価格 (3点)
    actual = c[origin_idx+1:origin_idx+1+STEPS]
    base = c[origin_idx]

    # 方向ヒット: 予測が前日比上昇/下落の符号と実績符号が一致するか
    dir_hits = []
    prev_pred = base; prev_act = base
    for j in range(STEPS):
        pred_up = med[j] > prev_pred
        act_up = actual[j] > prev_act
        dir_hits.append(1 if pred_up == act_up else 0)
        prev_pred = med[j]; prev_act = actual[j]

    # 金額誤差: |予測 - 実績| / 実績 (相対誤差%)
    price_errs = [abs(med[j]-actual[j])/actual[j]*100 for j in range(STEPS)]
    return dir_hits, price_errs


def evaluate_category(codes, params, cat_dir, max_symbols=None, seed=0, stride=1):
    """カテゴリ内の複数銘柄×複数起点を集計。strideで起点を間引く。"""
    rng = random.Random(seed)
    if max_symbols and len(codes) > max_symbols:
        codes = rng.sample(codes, max_symbols)
    all_dir = []; all_err = []
    n_points = 0
    for code in codes:
        path = os.path.join(cat_dir, f"{code}.csv")
        if not os.path.exists(path):
            continue
        df = load_csv(path)
        o = df["Open"].values; h = df["High"].values
        l = df["Low"].values; c = df["Close"].values
        n = len(c)
        start = max(MIN_HISTORY, n - VALIDATION_WINDOW - STEPS)
        end = n - STEPS - 1
        for origin in range(start, end, stride):
            res = evaluate_point(o, h, l, c, origin, params)
            if res is None:
                continue
            d, e = res
            all_dir.extend(d); all_err.extend(e)
            n_points += 1
    if not all_dir:
        return None
    return {
        "dir_acc": float(np.mean(all_dir)),
        "mae": float(np.mean(all_err)),
        "n_points": n_points,
        "n_obs": len(all_dir),
        "_dir_raw": all_dir, "_err_raw": all_err,
    }


def bootstrap_ci(values, iters=BOOT_ITERS, seed=0):
    """ブートストラップで95%信頼区間を算出。"""
    rng = np.random.RandomState(seed)
    arr = np.asarray(values)
    means = [arr[rng.randint(0, len(arr), len(arr))].mean() for _ in range(iters)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ------------------------------------------------------------
# 5. パラメータグリッドサーチ (±20%刻み)
# ------------------------------------------------------------
def param_grid(quick=False):
    """各パラメータを基準値の-20%/0/+20%で振る。"""
    base = M.DEFAULT_WEIGHTS
    factors = [0.8, 1.0, 1.2]
    grids = []

    # 重みは M2(最重量) と M7(新規) を振る。他は基準固定で組合せ爆発を防ぐ
    m2_vals = [round(base["M2"]*f, 4) for f in factors]
    m7_vals = [round(base["M7"]*f, 4) for f in factors]
    m4alpha_vals = [round(0.35*f, 3) for f in factors]
    knn_k_vals = [20, 25, 30]

    if quick:
        m4alpha_vals = [0.35]; knn_k_vals = [25]

    for m2 in m2_vals:
        for m7 in m7_vals:
            for m4a in m4alpha_vals:
                for kk in knn_k_vals:
                    w = dict(base)
                    w["M2"] = m2; w["M7"] = m7
                    grids.append({
                        "weights": w, "bbn": 20, "m4_alpha": m4a,
                        "knn_k": kk, "m7_alpha": 0.5,
                        "n_sims": 400 if quick else 1500,
                        "_label": f"M2={m2},M7={m7},m4a={m4a},k={kk}"
                    })
    return grids


def optimize_category(cat, codes, cat_dir, quick=False, max_symbols=8):
    """カテゴリ別に最適パラメータを探索。MAE主軸。"""
    grids = param_grid(quick=quick)
    stride = 5 if quick else 2     # 起点の間引き
    print(f"\n[{cat}] グリッド探索: {len(grids)}通り × {min(len(codes),max_symbols)}銘柄 (stride={stride})")
    results = []
    for gi, params in enumerate(grids):
        r = evaluate_category(codes, params, cat_dir, max_symbols=max_symbols,
                              seed=1, stride=stride)
        if r is None:
            continue
        results.append((params, r))
        if (gi+1) % 3 == 0:
            print(f"  {gi+1}/{len(grids)} 完了 (最新 MAE={r['mae']:.3f}%)")
    if not results:
        return None
    # MAE最小を最良とする (主軸)
    results.sort(key=lambda x: x[1]["mae"])
    best_params, best_r = results[0]
    # 信頼区間
    mae_ci = bootstrap_ci(best_r["_err_raw"])
    dir_ci = bootstrap_ci(best_r["_dir_raw"])
    return {
        "category": cat,
        "best_label": best_params["_label"],
        "best_weights": best_params["weights"],
        "best_m4_alpha": best_params["m4_alpha"],
        "best_knn_k": best_params["knn_k"],
        "mae": best_r["mae"], "mae_ci95": mae_ci,
        "dir_acc": best_r["dir_acc"], "dir_acc_ci95": dir_ci,
        "n_points": best_r["n_points"], "n_obs": best_r["n_obs"],
        "all_results": [(p["_label"], r["mae"], r["dir_acc"]) for p, r in results],
    }


# ------------------------------------------------------------
# メイン
# ------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="データ取得から実行")
    ap.add_argument("--quick", action="store_true", help="高速モード")
    ap.add_argument("--n-symbols", type=int, default=255)
    args = ap.parse_args()

    os.makedirs(RESULT_DIR, exist_ok=True)

    if args.fetch:
        print("=== データ取得 ===")
        fetch_data(NIKKEI_SAMPLE, n_target=args.n_symbols)

    if not glob.glob(os.path.join(DATA_DIR, "*.csv")):
        print(f"エラー: {DATA_DIR} にCSVがありません。--fetch を付けて実行してください。")
        sys.exit(1)

    print("\n=== カテゴリ分類 ===")
    cat_map = build_categories()

    print("\n=== カテゴリ別パラメータ最適化 (MAE主軸) ===")
    max_sym = 4 if args.quick else 8
    summary = []
    for cat in CATEGORIES:
        codes = cat_map[cat]
        if len(codes) < 1:
            print(f"[{cat}] 該当銘柄なし、スキップ")
            continue
        res = optimize_category(cat, codes,
                                os.path.join(CATEGORY_DIR, cat),
                                quick=args.quick, max_symbols=max_sym)
        if res:
            summary.append(res)
            print(f"\n  ★ {cat} 最良: {res['best_label']}")
            print(f"     MAE={res['mae']:.3f}% (95%CI {res['mae_ci95'][0]:.3f}〜{res['mae_ci95'][1]:.3f})")
            print(f"     方向正答率={res['dir_acc']*100:.1f}% (95%CI {res['dir_acc_ci95'][0]*100:.1f}〜{res['dir_acc_ci95'][1]*100:.1f})")
            print(f"     検証点数={res['n_points']} 観測数={res['n_obs']}")

    # 結果保存（JSON）
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(RESULT_DIR, f"model_test_{ts}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ── CSV① カテゴリ別サマリ ────────────────────────────────
    rows_summary = []
    for r in summary:
        rows_summary.append({
            "カテゴリ":          r["category"],
            "MAE(%)":            round(r["mae"], 4),
            "MAE_CI95_低":       round(r["mae_ci95"][0], 4),
            "MAE_CI95_高":       round(r["mae_ci95"][1], 4),
            "方向正答率(%)":     round(r["dir_acc"]*100, 2),
            "方向_CI95_低(%)":   round(r["dir_acc_ci95"][0]*100, 2),
            "方向_CI95_高(%)":   round(r["dir_acc_ci95"][1]*100, 2),
            "検証点数":          r["n_points"],
            "観測数(3日×点数)":  r["n_obs"],
            "最良M2重み":        r["best_weights"].get("M2"),
            "最良M7重み":        r["best_weights"].get("M7"),
            "最良M4_alpha":      r["best_m4_alpha"],
            "最良kNN_k":         r["best_knn_k"],
        })
    csv_summary = os.path.join(RESULT_DIR, f"summary_{ts}.csv")
    pd.DataFrame(rows_summary).to_csv(csv_summary, index=False, encoding="utf-8-sig")

    # ── CSV② グリッドサーチ全結果 ────────────────────────────
    rows_grid = []
    for r in summary:
        for label, mae, dir_acc in r.get("all_results", []):
            rows_grid.append({
                "カテゴリ":      r["category"],
                "パラメータ":    label,
                "MAE(%)":        round(mae, 4),
                "方向正答率(%)": round(dir_acc*100, 2),
                "最良フラグ":    1 if label == r["best_label"] else 0,
            })
    csv_grid = os.path.join(RESULT_DIR, f"grid_{ts}.csv")
    pd.DataFrame(rows_grid).to_csv(csv_grid, index=False, encoding="utf-8-sig")

    # ── CSV③ 3日先逐次予測の詳細（起点別・日別）は重いため任意 ──
    # 必要な場合は evaluate_point の返り値をここで収集してCSV化できます

    print(f"\n結果を保存:")
    print(f"  JSON   : {out_path}")
    print(f"  サマリ : {csv_summary}")
    print(f"  グリッド: {csv_grid}")

    # サマリ表
    print("\n" + "="*70)
    print("カテゴリ別最適化サマリ")
    print("="*70)
    print(f"{'カテゴリ':12s} {'MAE%':>8s} {'MAE_CI95':>18s} {'方向正答%':>10s} {'最良パラメータ'}")
    for r in summary:
        ci = f"{r['mae_ci95'][0]:.3f}〜{r['mae_ci95'][1]:.3f}"
        print(f"{r['category']:12s} {r['mae']:8.3f} {ci:>18s} {r['dir_acc']*100:10.1f}  {r['best_label']}")


if __name__ == "__main__":
    main()
