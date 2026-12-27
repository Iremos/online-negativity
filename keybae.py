"""키배는 길어질수록 어떻게 변할까? 두 사람이 번갈아 단 답글 1~6번째 비교
준비: people.py 와 내려받은 zip 2개가 있는 폴더에서 실행
실행: py -3.15 keybae.py

[결과를 보기 전에 정한 규칙]
- changemyview = 1차 분석, unpopularopinion = 재검증
- 대상: 두 사람이 한 줄로 번갈아 답글을 7번 이상 주고받은 대화. 1~6번째만 봄
  (모든 비교 답글이 다시 답을 받은 것이라, 중간에 끝난 대화가 섞이는 착시가 없음)
- 비교: 같은 대화의 후반(5~6번째) - 초반(1~2번째). 두 구간 모두 두 사람의 답글이 하나씩 들어감
- 지표 4개: 글자 수, 답장까지 걸린 시간, 'you' 계열 단어 비율, 부정 표현 비율
- 지표가 4개라 구간을 98.75%로 넓힘. 두 게시판에서 같은 방향으로 0을 벗어나야 '변한다'고 판정
"""
import re, sys
from pathlib import Path
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from people import BOARDS, rows, fields, index, clean

TURNS, MIN_TURNS, MAX_CHAINS, N_BOOT, SEED = 6, 7, 10000, 10000, 20261227
WORD = re.compile(r"[a-z]+(?:['\u2019][a-z]+)?", re.I)
YOU = re.compile(r"\b(?:you|your|yours|yourself|you['\u2019](?:re|ve|ll|d)|u|ur)\b", re.I)
THANKS = re.compile(r"\bthank(?:s| you)\b", re.I)

def chains(path):
    ids, par, usr, ts, cv, bad = index(path)
    pos = np.clip(np.searchsorted(ids, par), 0, len(ids) - 1)
    ok = (par > 0) & (ids[pos] == par) & (usr != usr[pos]) & (ts >= ts[pos]) & (ts[pos] > 0)
    ok &= ~np.isin(usr, bad) & ~np.isin(usr[pos], bad)
    up = np.where(ok, pos, -1)                                  # 상대의 댓글
    # 같은 두 사람이 이어 가는 답글인지: 나의 답글 -> 상대 -> 나
    up2 = np.where(up >= 0, up[np.maximum(up, 0)], -1)
    cont = (up >= 0) & (up2 >= 0) & (usr[np.maximum(up2, 0)] == usr)
    nxt = {}
    for i in np.flatnonzero(cont)[np.argsort(ts[cont], kind="stable")]:
        nxt.setdefault(int(up[i]), int(i))                      # 갈라지면 먼저 달린 답글을 따라감
    out = []
    for i in np.flatnonzero((up >= 0) & ~cont):                 # 두 사람의 첫 답글 = 1번째
        c = [int(i)]
        while c[-1] in nxt and len(c) < MIN_TURNS: c.append(nxt[c[-1]])
        if len(c) >= MIN_TURNS: out.append(c[:TURNS])
    c = np.array(out, dtype=np.int64).reshape(-1, TURNS)
    print(f"7번 이상 이어진 대화: {len(c):,}개", flush=True)
    if len(c) > MAX_CHAINS: c = c[np.sort(np.random.default_rng(SEED).choice(len(c), MAX_CHAINS, replace=False))]
    return ids[c], (ts[c] - ts[up[c]]) / 60, cv[c[:, 0]]

def measure(path):
    cid, delay, conv = chains(path)
    need, val, v = set(map(int, cid.ravel())), {}, SentimentIntensityAnalyzer()
    for d in rows(path):
        i = fields(d)[0]
        if i in need and i not in val:
            t = clean(d.get("text")); w = len(WORD.findall(t))
            if t in ("[deleted]", "[removed]") or w == 0: val[i] = (np.nan,) * 3; continue
            val[i] = (np.log(len(t)), 100 * len(YOU.findall(THANKS.sub(" ", t))) / w, 100 * v.polarity_scores(t)["neg"])
    x = np.array([[val.get(int(i), (np.nan,) * 3) for i in r] for r in cid])
    x = np.dstack([x[:, :, 0], np.log(delay + 1), x[:, :, 1], x[:, :, 2]])
    good = ~np.isnan(x).any(axis=(1, 2))
    return x[good], conv[good]

NAMES = ["글자 수", "답장까지 걸린 시간", "you 계열 단어 비율", "부정 표현 비율"]

def analyze(path):
    print(f"\n=== {path.name} ===", flush=True)
    x, conv = measure(path)
    _, g = np.unique(conv, return_inverse=True); G = g.max() + 1
    if G < 100: sys.exit("대화가 너무 적어 분석할 수 없습니다")
    print(f"분석한 대화 {len(x):,}개 / 글 {G:,}개")
    print("순서 | 글자 수(중앙값) | 답장 시간(중앙값, 분) | you 비율(100단어당) | 부정 표현(%)")
    for k in range(TURNS):
        print(f"  {k+1}  | {np.exp(np.median(x[:,k,0])):7.0f} | {np.exp(np.median(x[:,k,1]))-1:7.1f} | {x[:,k,2].mean():5.2f} | {x[:,k,3].mean():5.2f}")
    diff = x[:, 4:6].mean(axis=1) - x[:, 0:2].mean(axis=1)
    S = np.column_stack([np.bincount(g, diff[:, j], G) for j in range(4)]); n = np.bincount(g, minlength=G)
    rng = np.random.default_rng(SEED); B = np.empty((N_BOOT, 4))
    for i in range(N_BOOT):
        q = rng.integers(0, G, G); B[i] = S[q].sum(axis=0) / n[q].sum()
    lo, hi = np.percentile(B, [0.625, 99.375], axis=0); e = diff.mean(axis=0)
    print("후반(5~6번째) - 초반(1~2번째), 98.75% 구간")
    for j, name in enumerate(NAMES):
        if j < 2: f = lambda z: f"{100*(np.exp(z)-1):+.1f}%"
        else: f = lambda z: f"{z:+.2f}"
        print(f"  {name}: {f(e[j])}  [{f(lo[j])}, {f(hi[j])}]  | 표준화 크기 {e[j]/diff[:,j].std():+.2f}")
    return lo, hi

if __name__ == "__main__":
    paths = [Path(b + ".corpus.zip") for b in BOARDS]
    miss = [p.name for p in paths if not p.exists()]
    if miss: sys.exit("파일이 없습니다: " + ", ".join(miss))
    (l1, h1), (l2, h2) = (analyze(p) for p in paths)
    print("\n판정")
    for j, name in enumerate(NAMES):
        r = "늘어난다" if l1[j] > 0 and l2[j] > 0 else "줄어든다" if h1[j] < 0 and h2[j] < 0 else "결론 보류"
        print(f"  {name}: {r}")
