"""추가 탐색(결과를 본 뒤 정한 분석): 첫 언급이 부정적이면 180일 안에 다시 언급할 가능성이 다른가?
first_contact.py, tsv 2개와 같은 폴더에서 실행: python followup.py
"""
import numpy as np
import pandas as pd
from first_contact import load, BURN_IN_DAYS, SEED

WINDOW, N_BOOT = 180, 5000

def table(path):
    d = load(path)
    t0, t1 = d.t.min(), d.t.max()
    d = d[d.src != d.dst].drop_duplicates(["src", "dst", "post"]).sort_values(["t", "post"], kind="stable")
    g = d.groupby(["src", "dst"], sort=False)
    d["next"] = g.t.shift(-1)
    f = d[g.cumcount() == 0].copy()
    f = f[(f.t >= t0 + pd.Timedelta(days=BURN_IN_DAYS)) & (f.t <= t1 - pd.Timedelta(days=WINDOW))]
    f["neg"] = (f.label == -1).astype(float)
    f["again"] = ((f.next - f.t) <= pd.Timedelta(days=WINDOW)).astype(float)
    return f

def within(f):
    """같은 출발 커뮤니티 안에서 비교한 차이(부정 - 중립·긍정), 커뮤니티 단위 재표집."""
    x = f.neg - f.groupby("src").neg.transform("mean")
    y = f.again - f.groupby("src").again.transform("mean")
    s = pd.DataFrame({"src": f.src, "xy": x * y, "xx": x * x}).groupby("src").sum().to_numpy()
    s = s[s[:, 1] > 0]
    rng = np.random.default_rng(SEED)
    b = []
    for _ in range(N_BOOT):
        q = s[rng.integers(0, len(s), len(s))].sum(axis=0)
        b.append(q[0] / q[1])
    lo, hi = np.percentile(b, [2.5, 97.5])
    return s[:, 0].sum() / s[:, 1].sum(), lo, hi, len(s)

if __name__ == "__main__":
    for path in ["soc-redditHyperlinks-body.tsv", "soc-redditHyperlinks-title.tsv"]:
        f = table(path)
        r = f.groupby("neg").again.agg(["mean", "size"])
        print(f"\n=== {path} ===\n180일 안 재언급률 (0=중립·긍정, 1=부정):\n{r.round(4).to_string()}")
        e, lo, hi, n = within(f)
        print(f"같은 커뮤니티 안 비교: {e*100:+.2f}%p, 95% CI [{lo*100:+.2f}, {hi*100:+.2f}] | 커뮤니티 {n:,}")
        top = f[f.neg == 1].src.value_counts().index[:10]
        e, lo, hi, n = within(f[~f.src.isin(top)])
        print(f"부정 언급 상위 10곳 제외: {e*100:+.2f}%p, 95% CI [{lo*100:+.2f}, {hi*100:+.2f}] | 커뮤니티 {n:,}")
