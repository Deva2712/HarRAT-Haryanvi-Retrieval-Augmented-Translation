"""Prompt examples (plan Section 6, A.8): none / random / bm25 / dense, k per prompt. Run: python scripts/retrieve.py

The pool is training pairs only. For every query the pool excludes the pair itself, its whole episode,
near-duplicates and (main setting) its whole production. `restrict_production=False` is the index-overlap ablation.
"""
import hashlib, math, random
from collections import Counter, defaultdict
from itertools import chain
import numpy as np
from leakage import tokens
from splits import JACCARD, grams


def embed_chargram(texts, dim=512):
    """Hashed character-trigram vectors. A stand-in encoder for the self-check and the dry run, never for a real run."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for g in {t[j:j + 3] for j in range(max(1, len(t) - 2))}:
            out[i, int(hashlib.md5(g.encode()).hexdigest(), 16) % dim] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def embed_encoder(repo, revision, prefix="", batch=64):
    """Mean-pooled, L2-normalised sentence vectors from a Hugging Face encoder. Results are cached per text."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, cache = AutoModel.from_pretrained(repo, revision=revision).to(dev).eval(), {}

    @torch.no_grad()
    def embed(texts):
        todo = sorted({t for t in texts if t not in cache})
        for i in range(0, len(todo), batch):
            enc = tok([prefix + t for t in todo[i:i + batch]], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
            m = enc.attention_mask.unsqueeze(-1)
            v = torch.nn.functional.normalize((model(**enc).last_hidden_state * m).sum(1) / m.sum(1), dim=-1)
            cache.update(zip(todo[i:i + batch], v.float().cpu().numpy()))
        return np.stack([cache[t] for t in texts])
    return embed


def _bm25_orders(queries, docs, k1=1.5, b=0.75):
    toks = [tokens(d) for d in docs]
    avg, df, index = sum(map(len, toks)) / len(toks), Counter(), defaultdict(list)
    for j, d in enumerate(toks):
        for t, tf in Counter(d).items():
            df[t] += 1
            index[t].append((j, tf))
    for q in queries:
        s = Counter()
        for t in set(tokens(q)):
            idf = math.log(1 + (len(docs) - df[t] + 0.5) / (df[t] + 0.5))
            for j, tf in index.get(t, ()):
                s[j] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(toks[j]) / avg))
        yield [j for j, _ in s.most_common()]


def select(items, pool, side, how="none", k=3, restrict_production=True, seed=42, embed=None):
    """k pool pairs for each item, compared on `side` ('hindi' or 'haryanvi'). Returns a list of lists.

    Always returns exactly k per item (or all eligible, if fewer), so prompt length is matched across methods.
    """
    if how == "none" or k == 0:
        return [[] for _ in items]
    q, d = [x[side] for x in items], [p[side] for p in pool]
    if how == "random":     # seeded per item, so the examples do not depend on the order items arrive in
        orders = (random.Random(f"{seed}/{x['pair_id']}/{side}").sample(range(len(pool)), len(pool)) for x in items)
    elif how == "bm25":
        orders = _bm25_orders(q, d)
    elif how == "dense":
        P = embed(d)
        orders = (np.argsort(-(row @ P.T)) for i in range(0, len(q), 256) for row in embed(q[i:i + 256]))
    else:
        raise ValueError(how)
    out = []
    for x, order in zip(items, orders):
        g, picked, seen = grams(x[side]), [], set()
        for j in chain(order, range(len(pool))):        # fall back to pool order if the ranking runs out
            p = pool[j]
            if (j in seen or p["pair_id"] == x["pair_id"]
                    or (p["production_id"], p["episode_id"]) == (x["production_id"], x["episode_id"])
                    or (restrict_production and p["production_id"] == x["production_id"])):
                continue
            seen.add(j)
            pg = grams(p[side])
            if len(g & pg) / len(g | pg) >= JACCARD:
                continue
            picked.append(p)
            if len(picked) == k:
                break
        out.append(picked)
    return out


if __name__ == "__main__":
    mk = lambda i, prod, ep, t: dict(pair_id=f"p{i}", production_id=prod, episode_id=ep, hindi=t, haryanvi=t)
    pool = [mk(0, "A", "e1", "खेत में तरबूज की खेती करेंगे"), mk(1, "A", "e1", "खेत में पानी देना है"),
            mk(2, "A", "e2", "खेत में तरबूज की खेती करेंगे।"), mk(3, "B", "e1", "खेत में तरबूज बोएंगे"),
            mk(4, "B", "e2", "आज बाजार जाना है"), mk(5, "C", "e1", "कल बाजार बंद रहेगा"), mk(6, "C", "e2", "तुम्हें पता है ना")]
    for how in ("random", "bm25", "dense"):
        got = select(pool, pool, "hindi", how, k=2, embed=embed_chargram)
        assert all(len(g) == 2 for g in got), how
        for x, g in zip(pool, got):                      # never itself, never its own production
            assert all(p["production_id"] != x["production_id"] for p in g), (how, x, g)
        assert got == select(pool, pool, "hindi", how, k=2, embed=embed_chargram), how      # deterministic
    for how in ("bm25", "dense"):                        # nearest other-production neighbour comes first
        assert select(pool[:1], pool, "hindi", how, k=1, embed=embed_chargram)[0][0]["pair_id"] == "p3", how
    loose = select(pool[:1], pool, "hindi", "bm25", k=3, restrict_production=False)[0]
    ids = [p["pair_id"] for p in loose]
    assert "p0" not in ids and "p1" not in ids and "p2" not in ids, ids    # self, same episode, near-duplicate
    test_item = [mk(99, "J", "e1", "आज बाजार जाना है क्या")]
    assert select(test_item, pool, "hindi", "dense", k=1, embed=embed_chargram)[0][0]["pair_id"] == "p4"
    assert select(pool, pool, "hindi", "none") == [[]] * 7 and select(pool, pool, "hindi", "dense", k=0) == [[]] * 7
    print("ok")
