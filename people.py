"""익명의 두 사람이 다시 만나면 말투가 달라지는가? (레딧 답글, 개인 단위)
준비: py -3.15 -m pip install numpy vaderSentiment
실행: py -3.15 people.py      (자료가 없으면 자동으로 내려받습니다)

[결과를 보기 전에 정한 규칙]
- changemyview = 1차 분석, unpopularopinion = 재검증
- 점수: VADER 감정 점수 (-1 매우 부정 ~ +1 매우 긍정)
- 주 지표 '아는 사이 차이': A가 두 번째로 만난 B에게 쓴 답글
  - 같은 A가 30일 안에 처음 만난 다른 사람에게 쓴 답글
- 두 게시판의 95% 구간이 모두 0보다 크면 '더 우호적', 모두 작으면 '더 부정적'
- 둘 다 구간 전체가 -0.05~+0.05 안이면 '실질적 차이 없음', 나머지는 '결론 보류'
- 보조: 처음부터 말이 통한 사람끼리 다시 만난 것인지(선택), 만나면서 변한 것인지(변화)
"""
import html, json, re, sys, time, urllib.parse, urllib.request, zipfile
from array import array
from pathlib import Path
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

BOARDS = ["changemyview", "unpopularopinion"]
BASE = "https://zissou.infosci.cornell.edu/convokit/datasets/subreddit-corpus/"
DAYS, MARGIN, MAX_EVENTS, N_BOOT, SEED = 30, 0.05, 20000, 5000, 20261227
SKIP = {"[deleted]", "[removed]", "automoderator", "deltabot", ""}

def fetch(name):
    p = Path(name + ".corpus.zip")
    if p.exists(): return p
    groups = urllib.request.urlopen(BASE + "subreddit-groupings.txt", timeout=60).read().decode().splitlines()
    g = next((x for x in groups if "~-~" in x and x.split("~-~")[0] <= name <= x.split("~-~")[1]), None)
    if g is None: sys.exit(name + " 자료를 찾지 못했습니다")
    tmp = p.with_suffix(".part")
    with urllib.request.urlopen(BASE + "corpus-zipped/" + urllib.parse.quote(g, safe="~-") + "/" + p.name, timeout=60) as r, open(tmp, "wb") as f:
        size, done, last = int(r.headers.get("Content-Length") or 0), 0, 0
        while b := r.read(1 << 20):
            f.write(b); done += len(b)
            if time.time() - last > 5:
                print(f"  {name} 받는 중 {done/1e6:,.0f} / {size/1e6:,.0f} MB", flush=True); last = time.time()
    if size and done != size: sys.exit("다운로드가 끊겼습니다. 다시 실행하세요")
    tmp.replace(p); return p

def rows(path):
    with zipfile.ZipFile(path) as z:
        n = next(x for x in z.namelist() if x.endswith("utterances.jsonl"))
        with z.open(n) as f:
            for line in f: yield json.loads(line)

def key(i, conv):
    """글과 댓글 번호가 겹칠 수 있어 글은 음수로 구분"""
    try: v = int(i.split("_")[-1], 36)
    except (ValueError, AttributeError): return 0
    return -v if i == conv else v

def fields(d):
    conv = d.get("conversation_id") or d.get("root")
    parent = d.get("reply_to", d.get("reply-to"))
    who = d.get("speaker", d.get("user"))
    if isinstance(who, dict): who = who.get("id")
    return key(d["id"], conv), conv, key(parent, conv) if parent else 0, who or "", int(float(d.get("timestamp") or 0))

def index(path):
    names, ids, par, usr, ts, cv = {}, array("q"), array("q"), array("q"), array("q"), array("q")
    bad = set()
    for d in rows(path):
        i, conv, p, who, t = fields(d)
        if i == 0: continue
        u = names.setdefault(who, len(names))
        low = who.lower()
        if low in SKIP or low.endswith("bot"): bad.add(u)
        ids.append(i); par.append(p); usr.append(u); ts.append(t); cv.append(abs(key(conv, conv)))
    ids, par, usr, ts, cv = (np.frombuffer(a, dtype=np.int64) for a in (ids, par, usr, ts, cv))
    ids, first = np.unique(ids, return_index=True)
    return ids, par[first], usr[first], ts[first], cv[first], np.array(sorted(bad), dtype=np.int64)

def meetings(ids, par, usr, ts, cv, bad):
    """같은 글에서 처음 주고받은 답글 = 만남 1회. 만남 순서는 누가 먼저 답했든 두 사람 기준."""
    pos = np.clip(np.searchsorted(ids, par), 0, len(ids) - 1)
    ok = (par != 0) & (ids[pos] == par)
    r = np.flatnonzero(ok); a, b = usr[r], usr[pos[r]]
    keep = (a != b) & ~np.isin(a, bad) & ~np.isin(b, bad) & (ts[r] > 0)
    r, a, b = r[keep], a[keep], b[keep]
    pair = np.minimum(a, b) * (usr.max() + 1) + np.maximum(a, b)
    o = np.lexsort((ids[r], ts[r], cv[r], pair)); r, a, b, pair = r[o], a[o], b[o], pair[o]
    new = np.r_[True, (pair[1:] != pair[:-1]) | (cv[r][1:] != cv[r][:-1])]
    meet = np.cumsum(new) - 1
    m_pair, m_t = pair[new], ts[r][new]
    o = np.lexsort((m_t, m_pair)); mp = m_pair[o]
    start = np.r_[True, mp[1:] != mp[:-1]]
    st = np.flatnonzero(start); grp = np.cumsum(start) - 1
    k = np.empty(len(o), np.int64); n = np.empty(len(o), np.int64)
    k[o] = np.arange(len(o)) - st[grp] + 1; n[o] = np.bincount(grp)[grp]
    # 한 만남에서 A가 B에게 쓴 첫 답글만
    _, f = np.unique(meet * 2 + (a > b), return_index=True)
    return dict(id=ids[r][f], a=a[f], b=b[f], t=ts[r][f], pair=pair[f], k=k[meet][f], n=n[meet][f],
                post=(par[r][f] < 0).astype(np.int64))

def nearest(m, ev, pool):
    """같은 사람·같은 종류(글/댓글에 단 답글)·30일 이내에서, 다른 상대에게 쓴 가장 가까운 답글"""
    g = m["a"] * 2 + m["post"]
    pool = pool[np.lexsort((m["t"][pool], g[pool]))]
    pg, pt, pb = g[pool], m["t"][pool], m["b"][pool]
    lo, hi = np.searchsorted(pg, g[ev]), np.searchsorted(pg, g[ev], side="right")
    out = np.full(len(ev), -1)
    for j, e in enumerate(ev):
        if lo[j] == hi[j]: continue
        c = lo[j] + np.searchsorted(pt[lo[j]:hi[j]], m["t"][e]); best = DAYS * 86400 + 1
        for step, edge in ((-1, lo[j] - 1), (1, hi[j])):
            q = c - 1 if step < 0 else c
            while q != edge and abs(pt[q] - m["t"][e]) < best:
                if pb[q] != m["b"][e]: best = abs(pt[q] - m["t"][e]); out[j] = pool[q]; break
                q += step
    return out

def clean(s):
    s = "\n".join(x for x in html.unescape(s or "").split("\n") if not x.lstrip().startswith(">"))
    return re.sub(r"https?://\S+", " ", s).strip()

def boot(diff, who):
    _, g = np.unique(who, return_inverse=True)
    s, c = np.bincount(g, diff), np.bincount(g)
    rng = np.random.default_rng(SEED); b = np.empty(N_BOOT)
    for i in range(N_BOOT):
        q = rng.integers(0, len(s), len(s)); b[i] = s[q].sum() / c[q].sum()
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(d=diff.mean(), lo=lo, hi=hi, n=len(diff), people=len(s))

def analyze(path):
    m = meetings(*index(path))
    npairs = len(np.unique(m["pair"])); again = len(np.unique(m["pair"][m["n"] >= 2]))
    print(f"\n=== {path.name} ===\n말을 섞은 쌍 {npairs:,} | 다른 글에서 다시 만난 쌍 {again:,} ({100*again/max(npairs,1):.1f}%)")
    d = m["pair"] * 2 + (m["a"] > m["b"])
    k1, k2 = np.flatnonzero(m["k"] == 1), np.flatnonzero(m["k"] == 2)
    _, i1, i2 = np.intersect1d(d[k1], d[k2], return_indices=True)
    s1, s2 = k1[i1], k2[i2]
    c2 = nearest(m, s2, k1)                                        # 재회 무렵, 처음 만난 다른 사람
    c1 = nearest(m, s1, np.flatnonzero((m["k"] == 1) & (m["n"] == 1)))  # 첫 만남 무렵, 다시 안 만난 사람
    ok = np.flatnonzero((c1 >= 0) & (c2 >= 0))
    if len(ok) > MAX_EVENTS: ok = np.sort(np.random.default_rng(SEED).choice(ok, MAX_EVENTS, replace=False))
    s1, s2, c1, c2 = s1[ok], s2[ok], c1[ok], c2[ok]
    need = {int(x) for x in np.r_[m["id"][s1], m["id"][s2], m["id"][c1], m["id"][c2]]}
    vader, score = SentimentIntensityAnalyzer(), {}
    for u in rows(path):
        i = fields(u)[0]
        if i in need and i not in score:
            x = clean(u.get("text"))
            score[i] = vader.polarity_scores(x)["compound"] if x and x not in ("[deleted]", "[removed]") else np.nan
    v = [np.array([score[int(i)] for i in m["id"][x]]) for x in (s1, s2, c1, c2)]
    good = ~np.isnan(np.array(v)).any(axis=0); v1, v2, w1, w2 = (x[good] for x in v); who = m["a"][s1][good]
    if len(np.unique(who)) < 30: sys.exit("비교할 사람이 30명 미만이라 분석할 수 없습니다")
    print("평균 감정 점수 | 부정 답글 비율(-0.05 이하)")
    for name, x in [("다시 만날 사람, 첫 만남", v1), ("같은 사람, 두 번째 만남", v2), ("첫 만남 무렵 한 번뿐인 상대", w1), ("재회 무렵 처음 보는 상대", w2)]:
        print(f"  {name}: {x.mean():+.3f} | {100*(x <= -0.05).mean():.1f}%")
    out = {}
    for name, x in [("[주 지표] 아는 사이 차이", v2 - w2), ("[보조] 선택: 다시 만날 사람은 처음부터 달랐나", v1 - w1),
                    ("[보조] 변화: 첫 만남에서 두 번째로", v2 - v1)]:
        r = boot(x, who); out[name] = r
        print(f"{name}: {r['d']:+.4f}, 95% CI [{r['lo']:+.4f}, {r['hi']:+.4f}] | 비교 {r['n']:,} / 사람 {r['people']:,}")
    return out["[주 지표] 아는 사이 차이"]

def verdict(a, b):
    small = all(-MARGIN < r["lo"] and r["hi"] < MARGIN for r in (a, b))
    tail = " (단, 차이는 아주 작음)" if small else ""
    if a["lo"] > 0 and b["lo"] > 0: return "다시 만난 상대에게 더 우호적" + tail
    if a["hi"] < 0 and b["hi"] < 0: return "다시 만난 상대에게 더 부정적" + tail
    return "실질적 차이 없음 (두 게시판 모두 ±0.05 안)" if small else "결론 보류"

if __name__ == "__main__":
    paths = [fetch(b) for b in BOARDS]
    r = [analyze(p) for p in paths]
    print("\n판정:", verdict(*r))
