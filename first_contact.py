"""첫 접촉 가설 검증: 커뮤니티 A가 B를 처음 언급할 때가 이후보다 더 부정적인가?
준비: pip install pandas numpy
데이터(같은 폴더에 저장): https://snap.stanford.edu/data/soc-RedditHyperlinks.html
  soc-redditHyperlinks-body.tsv  = 1차 분석 / soc-redditHyperlinks-title.tsv = 재검증
실행: python first_contact.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

K = 5                 # 같은 쌍의 1~5번째 언급을 비교
BURN_IN_DAYS = 180    # 데이터 시작 전에 이미 만난 쌍을 줄이기 위한 제외 기간
SEED, N_BOOT = 20261227, 5000
COLS = ["SOURCE_SUBREDDIT", "TARGET_SUBREDDIT", "POST_ID", "TIMESTAMP"]

def load(path):
    head = pd.read_csv(path, sep="\t", nrows=0).columns
    label = "LINK_SENTIMENT" if "LINK_SENTIMENT" in head else "POST_LABEL"
    d = pd.read_csv(path, sep="\t", usecols=COLS + [label])
    d = d.rename(columns={"SOURCE_SUBREDDIT": "src", "TARGET_SUBREDDIT": "dst",
                          "POST_ID": "post", "TIMESTAMP": "t", label: "label"})
    d["t"] = pd.to_datetime(d["t"])
    return d

def prepare(d):
    d = d[d.src != d.dst].drop_duplicates(["src", "dst", "post"]).copy()
    assert set(d.label.unique()) <= {-1, 1}, "라벨이 -1/1이 아닙니다"
    d["neg"] = (d.label == -1).astype(float)
    d = d.sort_values(["t", "post"], kind="stable")
    month = d.t.dt.year * 12 + d.t.dt.month
    d["adj"] = d.neg - d.groupby(month).neg.transform("mean")   # 시기별 분위기 보정
    g = d.groupby(["src", "dst"], sort=False)
    d["k"] = g.cumcount() + 1
    d["n"] = g.neg.transform("size")
    first = g.t.transform("min")
    return d[first >= d.t.min() + pd.Timedelta(days=BURN_IN_DAYS)]

def effect(p, col, n_boot=N_BOOT, seed=SEED):
    """첫 언급 부정률 - 2~K번째 평균. 같은 쌍끼리 비교, 신뢰구간은 출발 커뮤니티 단위 재표집."""
    w = p[(p.n >= K) & (p.k <= K)].pivot(index=["src", "dst"], columns="k", values=col)
    diff = w[1] - w[list(range(2, K + 1))].mean(axis=1)
    s = diff.groupby(level="src").agg(["sum", "size"]).to_numpy(float)
    rng = np.random.default_rng(seed)
    b = np.empty(n_boot)
    for i in range(n_boot):
        q = s[rng.integers(0, len(s), len(s))].sum(axis=0)
        b[i] = q[0] / q[1]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(pairs=len(w), sources=len(s), diff=diff.mean(), lo=lo, hi=hi)

def report(path):
    p = prepare(load(path))
    print(f"\n=== {path} ===")
    out = {}
    for col, name in [("adj", "시기 보정(주 분석)"), ("neg", "보정 없음")]:
        r = out[col] = effect(p, col)
        print(f"{name}: 차이 {r['diff']*100:+.2f}%p, 95% CI [{r['lo']*100:+.2f}, {r['hi']*100:+.2f}]"
              f" | 쌍 {r['pairs']:,} / 출발 커뮤니티 {r['sources']:,}")
    panel = p[(p.n >= K) & (p.k <= K)]
    curve = panel.groupby("k").neg.agg(["mean", "size"]).rename(columns={"mean": "neg_rate"})
    print("만남 순서별 부정률 (같은 쌍만):\n", curve.round(4).to_string())
    f = p[p.k == 1]
    back = f.assign(again=f.n >= 2).groupby("neg").again.agg(["mean", "size"])
    print("이탈 점검: 첫 언급이 중립·긍정(0)/부정(1)일 때 다시 언급한 비율:\n", back.round(4).to_string())
    curve.to_csv(Path(path).stem + "_curve.csv")
    return out["adj"]

def verdict(a, b):
    if a["lo"] > 0 and b["lo"] > 0: return "지지: 두 자료 모두 첫 언급이 더 부정적"
    if a["hi"] < 0 and b["hi"] < 0: return "반대: 두 자료 모두 첫 언급이 덜 부정적"
    return "결론 보류: 두 자료에서 같은 방향으로 확인되지 않음"

if __name__ == "__main__":
    files = ["soc-redditHyperlinks-body.tsv", "soc-redditHyperlinks-title.tsv"]
    missing = [f for f in files if not Path(f).exists()]
    if missing: sys.exit("파일이 없습니다: " + ", ".join(missing))
    a, b = (report(f) for f in files)
    print("\n판정:", verdict(a, b))
