"""
mirage_models.py
================
index.html の Mirage Ensemble+ (M1〜M7 + GARCH) を Python へ忠実移植したモジュール。
モデル検証 (model_test.py) から import して使用する。

各モデルは JS 実装と同一のアルゴリズム・定数を保持する。
パラメータはデフォルト引数として外出しし、グリッドサーチで上書き可能にしている。
"""
import numpy as np
from math import log, sqrt, exp, erf, pi

# ============================================================
# 数学ユーティリティ (JS の erf / normCdf / invNorm を移植)
# ============================================================
SQRT2 = sqrt(2.0)

def norm_cdf(z):
    return 0.5 * (1.0 + erf(z / SQRT2))

def inv_norm(p):
    """標準正規分布の逆関数 (Beasley-Springer-Moro 近似, JS版と同一係数)"""
    p = min(max(p, 1e-6), 1 - 1e-6)
    a = [-39.69683028665376, 220.9460984245205, -275.9285104469687,
         138.357751867269, -30.66479806614716, 2.506628277459239]
    b = [-54.47609879822406, 161.5858368580409, -155.6989798598866,
         66.80131188771972, -13.28068155288572]
    c = [-0.007784894002430293, -0.3223964580411365, -2.400758277161838,
         -2.549732539343734, 4.374664141464968, 2.938163982698783]
    d = [0.007784695709041462, 0.3224671290700398, 2.445134137142996,
         3.754408661907416]
    pl = 0.02425
    if p < pl:
        q = sqrt(-2 * log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
               ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > 1 - pl:
        q = sqrt(-2 * log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

def log_ret(c):
    c = np.asarray(c, dtype=float)
    return np.log(c[1:] / c[:-1])

def ema(x, n):
    x = np.asarray(x, dtype=float)
    a = 2.0 / (n + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i-1]
    return out

def rsi_arr(c, n=14):
    c = np.asarray(c, dtype=float)
    out = np.full(len(c), 50.0)
    au = ad = 0.0
    for i in range(1, len(c)):
        d = c[i] - c[i-1]
        up = max(d, 0); dn = max(-d, 0)
        if i == 1:
            au, ad = up, dn
        else:
            au = (au*(n-1)+up)/n
            ad = (ad*(n-1)+dn)/n
        out[i] = 100 - 100/(1 + au/max(ad, 1e-9))
    return out

def macd_arr(c, f=12, s=26, g=9):
    ef = ema(c, f); es = ema(c, s)
    line = ef - es
    sig = ema(line, g)
    return line, sig, line - sig

def bollinger(x, n):
    x = np.asarray(x, dtype=float)
    if len(x) < n:
        return None
    mid, sd = [], []
    for i in range(n-1, len(x)):
        w = x[i-n+1:i+1]
        m = w.mean()
        mid.append(m)
        sd.append(sqrt(((w-m)**2).sum()/n))
    return np.array(mid), np.array(sd)


# ============================================================
# GARCH(1,1) — 座標降下法による準MLE (JS版を忠実移植)
# ============================================================
def garch_vol(r):
    r = np.asarray(r, dtype=float)
    T = len(r)
    if T < 40:
        return {"sigma": sqrt((r*r).sum()/max(T,1)), "alpha": None,
                "beta": None, "persistence": None}
    var_full = (r*r).sum()/T

    def calc_s2(omega, alpha, beta):
        s2 = np.empty(T)
        s2[0] = var_full
        for t in range(1, T):
            s2[t] = max(omega + alpha*r[t-1]**2 + beta*s2[t-1], 1e-12)
        return s2

    def loglik(omega, alpha, beta):
        if omega <= 0 or alpha < 0 or beta < 0 or alpha+beta >= 0.9999:
            return -np.inf
        s2 = calc_s2(omega, alpha, beta)
        ll = -0.5 * np.sum(np.log(s2[1:]) + r[1:]**2/s2[1:])
        return ll if np.isfinite(ll) else -np.inf

    omega = var_full*0.02; alpha = 0.08; beta = 0.90
    for _ in range(25):
        # omega
        bestLL, bestV = -np.inf, omega
        for k in range(31):
            v = var_full*0.001 + (var_full*0.3 - var_full*0.001)*k/30
            ll = loglik(v, alpha, beta)
            if ll > bestLL: bestLL, bestV = ll, v
        omega = bestV
        # alpha
        bestLL, bestV = -np.inf, alpha
        for k in range(31):
            v = 0.01 + 0.39*k/30
            if v + beta >= 0.9999: continue
            ll = loglik(omega, v, beta)
            if ll > bestLL: bestLL, bestV = ll, v
        alpha = bestV
        # beta
        bestLL, bestV = -np.inf, beta
        bHi = min(0.98, 0.9998 - alpha)
        for k in range(31):
            v = 0.50 + (bHi-0.50)*k/30
            ll = loglik(omega, alpha, v)
            if ll > bestLL: bestLL, bestV = ll, v
        beta = bestV

    s2 = calc_s2(omega, alpha, beta)
    s2_next = max(omega + alpha*r[-1]**2 + beta*s2[-1], 1e-12)
    return {"sigma": sqrt(s2_next), "omega": omega,
            "alpha": round(alpha,4), "beta": round(beta,4),
            "persistence": round(alpha+beta,4)}

def eff_vol(r):
    g = garch_vol(r)
    return g["sigma"]


# ============================================================
# M1: ブートストラップ Monte Carlo
# ============================================================
def m1_bootstrap(r, steps, n_sims=2500, block=3):
    r = np.asarray(r, dtype=float)
    if len(r) < 40:
        return None
    nblk = int(np.ceil(steps/block))
    scale = eff_vol(r) / max(r.std(ddof=1), 1e-9)
    m = r.mean()
    rc = (r - m)*scale + m       # 較正済みリターン系列
    # 各シミュレーションのブロック開始位置をまとめて抽選
    starts = np.random.randint(0, len(r)-block, size=(n_sims, nblk))
    samples = np.empty((n_sims, steps))
    for s in range(n_sims):
        k = 0
        for b in range(nblk):
            st = starts[s, b]
            take = min(block, steps-k)
            samples[s, k:k+take] = rc[st:st+take]
            k += take
    cums = samples.sum(axis=1)
    return {"pUp": float((cums > 0).mean()), "samples": samples}


# ============================================================
# M2: パターン類似 kNN
# ============================================================
def m2_knn(r, steps, window=10, k=25):
    r = np.asarray(r, dtype=float)
    n_hist = len(r) - window - steps
    if n_hist < 60:
        return None
    tgt = r[-window:]
    tz = (tgt - tgt.mean()) / (tgt.std(ddof=1) + 1e-9)
    dists = []
    for i in range(n_hist):
        w = r[i:i+window]
        wz = (w - w.mean()) / (w.std(ddof=1) + 1e-9)
        d = float(((wz - tz)**2).sum())
        dists.append((d, i))
    dists.sort(key=lambda x: x[0])
    futs = [float(r[i+window:i+window+steps].sum()) for _, i in dists[:k]]
    n_up = sum(1 for v in futs if v > 0)
    return {"pUp": n_up/len(futs), "nUp": n_up, "k": len(futs)}


# ============================================================
# M3: ARMA 自動選定 (CSS + AIC)
# ============================================================
def m3_arma(r, steps, pmax=3, qmax=3):
    r = np.asarray(r, dtype=float)
    if len(r) < 60:
        return None
    T = len(r)
    mu = r.mean()
    rc = r - mu

    def css_estimate(p, q):
        if p == 0 and q == 0:
            sse = float((rc*rc).sum())
            return {"phi": [], "theta": [], "sse": sse, "resid": rc.copy()}
        n_param = p + q
        start = max(p, q)
        if T - start < n_param + 10:
            return None
        phi = np.zeros(p); theta = np.zeros(q)
        if p > 0:
            R = np.zeros(p+1)
            for kk in range(p+1):
                for t in range(kk, T):
                    R[kk] += rc[t]*rc[t-kk]
            R /= T
            phi[0] = R[1]/max(R[0], 1e-18)
            for i in range(1, p):
                phi[i] = phi[0]*(0.5**i)

        def calc_resid(phi, theta):
            # AR部はベクトル化 (e に依存しない)
            ar = rc.copy()
            for i in range(p):
                ar[i+1:] -= phi[i]*rc[:T-i-1]
            if q == 0:
                return ar
            # MA部のみ逐次 (e に依存)
            e = np.zeros(T)
            for t in range(T):
                v = ar[t]
                for j in range(q):
                    if t-j-1 >= 0: v -= theta[j]*e[t-j-1]
                e[t] = v
            return e

        lr = 0.01; eps = 1e-5
        iters = 60 if q > 0 else 30   # MA無しは収束が速い
        for _ in range(iters):
            e = calc_resid(phi, theta)
            sse = float((e[start:]**2).sum())
            for i in range(p):
                phi[i] += eps
                sse2 = float((calc_resid(phi, theta)[start:]**2).sum())
                phi[i] -= eps
                phi[i] -= lr*(sse2-sse)/eps
                phi[i] = max(-0.99, min(0.99, phi[i]))
            for j in range(q):
                theta[j] += eps
                sse2 = float((calc_resid(phi, theta)[start:]**2).sum())
                theta[j] -= eps
                theta[j] -= lr*(sse2-sse)/eps
                theta[j] = max(-0.99, min(0.99, theta[j]))
        resid = calc_resid(phi, theta)
        sse = float((resid[start:]**2).sum())
        if not np.isfinite(sse):
            return None
        return {"phi": phi, "theta": theta, "sse": sse, "resid": resid}

    best_aic = np.inf; best = None; bp = bq = 0
    for p in range(pmax+1):
        for q in range(qmax+1):
            res = css_estimate(p, q)
            if res is None: continue
            n_param = p+q+1
            n_eff = T - max(p, q)
            if n_eff <= n_param: continue
            sigma2 = res["sse"]/n_eff
            if sigma2 <= 0: continue
            aic = n_eff*log(sigma2) + 2*n_param
            if aic < best_aic:
                best_aic, best, bp, bq = aic, res, p, q
    if best is None:
        return None

    phi, theta, resid = best["phi"], best["theta"], best["resid"]
    r_ext = list(rc); e_ext = list(resid)
    for _ in range(steps):
        v = 0.0
        for i in range(bp): v += phi[i]*(r_ext[-1-i] if len(r_ext) > i else 0)
        for j in range(bq): v += theta[j]*(e_ext[-1-j] if len(e_ext) > j else 0)
        r_ext.append(v); e_ext.append(0.0)
    forecast = r_ext[-steps:]
    e_cum = sum(forecast) + mu*steps
    sig = max(r.std(ddof=1), 1e-9)
    rho1 = best["phi"][0] if bp > 0 else 0.0
    regime = "モメンタム" if rho1 > 0.05 else ("平均回帰" if rho1 < -0.05 else "ランダム的")
    return {"pUp": norm_cdf(e_cum/(sig*sqrt(steps))), "eCum": e_cum,
            "bestP": bp, "bestQ": bq, "bestAic": round(best_aic, 2),
            "rho": rho1, "regime": regime}


# ============================================================
# M4: テクニカルスコアリング
# ============================================================
def m4_technical(c, bbn=20, alpha=0.35):
    c = np.asarray(c, dtype=float)
    score = 0
    rs = rsi_arr(c)[-1]
    if rs < 30: score += 2
    elif rs > 70: score -= 2
    line, sig, hist = macd_arr(c)
    n = len(c)-1
    if line[n] > sig[n] and hist[n] > hist[n-1]: score += 2
    elif line[n] < sig[n] and hist[n] < hist[n-1]: score -= 2
    if len(c) > 25:
        s5 = c[-5:].mean(); s25 = c[-25:].mean()
        score += 1 if s5 > s25 else -1
    bb = bollinger(c, bbn)
    if bb is not None:
        mid, sd = bb
        bb_dev = (c[-1]-mid[-1])/max(sd[-1], 1e-9)
        if bb_dev <= -2: score += 2 if bb_dev <= -3 else 1
        elif bb_dev >= 2: score -= 2 if bb_dev >= 3 else 1
    score += 1 if c[-1] > c[-2] else -1
    return {"pUp": 1/(1+exp(-alpha*score)), "score": score, "rsi": rs}


# ============================================================
# M7: ローソク足パターンスコアリング (簡易版)
#   detectPatterns の主要パターンを移植。フル61種ではなく
#   検証に効く代表パターンを実装 (単体・2本・3本の核)。
#   グループ重み・時系列減衰のスキームは JS版と同一。
# ============================================================
M7_GRP_W = {"酒田":1.00, "3本":0.70, "継続":0.60, "2本":0.50, "窓":0.40, "単体":0.20}

def detect_patterns(o, h, l, c):
    """主要ローソク足パターンを検出 (i, name, grp, dir) のリストを返す"""
    o = np.asarray(o, float); h = np.asarray(h, float)
    l = np.asarray(l, float); c = np.asarray(c, float)
    n = len(c)
    pats = []
    if n < 15:
        return pats
    body = np.abs(c - o)
    rng = h - l
    avg_body = np.array([body[max(0,i-14):i].mean() if i > 0 else body[0] for i in range(n)])

    for i in range(2, n):
        bl_ = body[i]; rg = max(rng[i], 1e-9)
        up = h[i] - max(o[i], c[i]); lo = min(o[i], c[i]) - l[i]
        bull = c[i] >= o[i]
        big = bl_ >= 1.6*max(avg_body[i], 1e-9)
        small = bl_ <= 0.45*max(avg_body[i], 1e-9)
        # 単体
        if bl_ <= 0.10*rg:
            pats.append((i, "十字線", "単体", 0))
        elif lo >= 0.6*rg and up <= 0.1*rg:
            pats.append((i, "トンボ", "単体", 1))
        elif up >= 0.6*rg and lo <= 0.1*rg:
            pats.append((i, "墓石", "単体", -1))
        elif big and bull:
            pats.append((i, "大陽線", "単体", 1))
        elif big and not bull:
            pats.append((i, "大陰線", "単体", -1))
        elif lo >= 2*bl_ and lo >= 0.4*rg and bull:
            pats.append((i, "下影陽線", "単体", 1))
        elif up >= 2*bl_ and up >= 0.4*rg and not bull:
            pats.append((i, "上影陰線", "単体", -1))
        # 2本組: 包み足
        if i >= 1:
            pb = body[i-1]
            prev_bull = c[i-1] >= o[i-1]
            if bull and not prev_bull and bl_ > pb and c[i] >= o[i-1] and o[i] <= c[i-1]:
                pats.append((i, "陽の包み足", "2本", 1))
            elif not bull and prev_bull and bl_ > pb and o[i] >= c[i-1] and c[i] <= o[i-1]:
                pats.append((i, "陰の包み足", "2本", -1))
        # 3本組: 明けの明星 / 宵の明星
        if i >= 2:
            b0bull = c[i-2] >= o[i-2]
            mid_small = body[i-1] <= 0.5*max(avg_body[i-1], 1e-9)
            if not b0bull and mid_small and bull and big:
                pats.append((i, "明けの明星", "3本", 1))
            elif b0bull and mid_small and not bull and big:
                pats.append((i, "宵の明星", "3本", -1))
        # 3本組: 赤三兵 / 三羽烏
        if i >= 2:
            if c[i] > c[i-1] > c[i-2] and bull and (c[i-1] >= o[i-1]) and (c[i-2] >= o[i-2]):
                pats.append((i, "赤三兵", "3本", 1))
            elif c[i] < c[i-1] < c[i-2] and not bull and (c[i-1] < o[i-1]) and (c[i-2] < o[i-2]):
                pats.append((i, "三羽烏", "3本", -1))
    return pats

def m7_pattern(o, h, l, c, win=14, alpha=0.5):
    pats = detect_patterns(o, h, l, c)
    T = len(c) - 1
    recent = [p for p in pats if (T - p[0]) <= win]
    if not recent:
        return {"pUp": 0.5, "score": 0.0}
    score = 0.0
    for (i, name, grp, dirn) in recent:
        d = T - i
        w_grp = M7_GRP_W.get(grp, 0.20)
        w_time = max(0, 1 - d/win)
        score += dirn * w_grp * w_time
    pUp = 1/(1+exp(-alpha*score))
    return {"pUp": pUp, "score": round(score, 4)}


# ============================================================
# アンサンブル統合
# ============================================================
DEFAULT_WEIGHTS = {"M1":0.19, "M2":0.24, "M3":0.08, "M4":0.16, "M7":0.12}
# 注: M5(ニュース)/M6(マクロ)は過去再現が困難なため検証では除外。
#     重みは有効モデルで正規化されるので問題ない。

DRIFT_SHRINK = 0.5

def ensemble(close_full, steps, o_full=None, h_full=None, l_full=None,
             weights=None, bbn=20, m4_alpha=0.35, knn_k=25, knn_window=10,
             m7_win=14, m7_alpha=0.5, arma_pmax=3, arma_qmax=3,
             n_sims=2500):
    """
    Mirage Ensemble+ (M1〜M4,M7 + GARCH)。
    検証用に M5/M6 を除外。返り値に pEns とファン中央値(med配列)を含む。
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS
    close_full = np.asarray(close_full, dtype=float)
    r = log_ret(close_full)
    s0 = close_full[-1]

    m1 = m1_bootstrap(r, steps, n_sims=n_sims)
    m2 = m2_knn(r, steps, window=knn_window, k=knn_k)
    m3 = m3_arma(r, steps, pmax=arma_pmax, qmax=arma_qmax)
    m4 = m4_technical(close_full, bbn=bbn, alpha=m4_alpha)
    m7 = None
    if o_full is not None:
        m7 = m7_pattern(o_full, h_full, l_full, close_full, win=m7_win, alpha=m7_alpha)

    votes, ws = [], []
    def add(m, key):
        if m is not None:
            votes.append(m["pUp"]); ws.append(weights[key])
    add(m1, "M1"); add(m2, "M2"); add(m3, "M3"); add(m4, "M4"); add(m7, "M7")

    wsum = sum(ws)
    w = [x/wsum for x in ws]
    p_ens = sum(v*w[i] for i, v in enumerate(votes))

    # ファン生成
    p_fan = 0.5 + DRIFT_SHRINK*(p_ens - 0.5)
    g = garch_vol(r)
    sigma = g["sigma"]
    d = inv_norm(p_fan) * sigma / sqrt(steps)

    if m1 is not None:
        samples = m1["samples"]
    else:
        samples = sigma*(np.random.random((n_sims, steps))*2 - 1)
    gm = samples.mean()
    # ベクトル化: 各パスの累積和に (-gm+d)*step を加算
    adj = samples - gm + d
    cum = np.cumsum(adj, axis=1)
    paths = s0*np.exp(cum)
    med = [float(np.percentile(paths[:, j], 50)) for j in range(steps)]

    return {"pEns": p_ens, "med": med, "sigma": sigma,
            "garch": g, "models": {"M1":m1,"M2":m2,"M3":m3,"M4":m4,"M7":m7}}
