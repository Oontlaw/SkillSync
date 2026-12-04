"""Graph ML — Node Collaboration Roles, Pairwise Lifetime Shift, and Edge Fade Risk.

Enriches the interaction graph (`/interaction-graph/data`) with:
1. Unsupervised node role clustering (KMeans over structural + UserBehaviorState features)
2. Pairwise shift detection comparing trailing PairScore against 6-month PairLifetime EWMA
3. Supervised edge-fade risk prediction trained on monthly PairScoresHistory transitions

Strictly omits per-pair `unaddressed_rate` from non-admin graph payloads.
"""

import math
import os
from collections import defaultdict
from datetime import datetime

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from database import PairLifetime, PairScoresHistory, UserBehaviorState

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
GRAPH_FADE_PATH = os.path.join(MODELS_DIR, "graph_fade.joblib")
MIN_TRANSITIONS = 15
MIN_FADE_POSITIVES = 4


def _build_fade_training_data():
    """Build chronological (month_t -> month_t+1) transition samples from PairScoresHistory."""
    rows = PairScoresHistory.query.order_by(PairScoresHistory.month.asc()).all()
    if not rows:
        return np.empty((0, 6)), np.array([], dtype=int), 0

    by_pair = defaultdict(dict)
    all_months = sorted({r.month for r in rows})
    for r in rows:
        by_pair[(r.guild_id, r.pinger_id, r.pingee_id)][r.month] = r

    if len(all_months) < 2:
        return np.empty((0, 6)), np.array([], dtype=int), 0

    samples = []
    for idx in range(len(all_months) - 1):
        m_cur = all_months[idx]
        m_next = all_months[idx + 1]
        m_prev = all_months[idx - 1] if idx > 0 else None
        for key, months_map in by_pair.items():
            cur = months_map.get(m_cur)
            if cur is None or (cur.sample_size or 0) < 5:
                continue
            nxt = months_map.get(m_next)
            nxt_samples = (nxt.sample_size or 0) if nxt is not None else 0
            y_fade = 1 if nxt_samples < 0.3 * float(cur.sample_size) else 0

            prev = months_map.get(m_prev) if m_prev else None
            aff_cur = float(cur.affinity_score or 0.0)
            aff_delta = (aff_cur - float(prev.affinity_score or 0.0)) if prev else 0.0
            samples.append(
                (
                    m_cur,
                    [
                        math.log1p(cur.sample_size or 0),
                        aff_cur,
                        float(cur.return_rate if cur.return_rate is not None else 0.5),
                        math.log1p(float(cur.median_response_minutes or 0.0)),
                        math.log1p(cur.conversations or 0),
                        aff_delta,
                    ],
                    y_fade,
                )
            )

    if not samples:
        return np.empty((0, 6)), np.array([], dtype=int), 0
    samples.sort(key=lambda item: item[0])
    X = np.array([s[1] for s in samples], dtype=float)
    y = np.array([s[2] for s in samples], dtype=int)
    return X, y, int(y.sum())


def train_fade_model():
    """Train LogisticRegression classifier predicting edge collaboration fade."""
    X, y, n_pos = _build_fade_training_data()
    if len(y) < MIN_TRANSITIONS or n_pos < MIN_FADE_POSITIVES or len(np.unique(y)) < 2:
        return {
            "status": "skipped",
            "reason": f"Only {len(y)} monthly transitions ({n_pos} fades); need >= {MIN_TRANSITIONS}/{MIN_FADE_POSITIVES}",
        }

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
    ])
    cv_acc = None
    if len(y) >= 25:
        try:
            accs = []
            for tr, te in TimeSeriesSplit(n_splits=3).split(X):
                if len(np.unique(y[tr])) < 2:
                    continue
                fold = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
                ])
                fold.fit(X[tr], y[tr])
                accs.append(float(fold.score(X[te], y[te])))
            if accs:
                cv_acc = round(float(np.mean(accs)), 4)
        except Exception:
            pass
    pipe.fit(X, y)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(
        {
            "version": 1,
            "pipeline": pipe,
            "samples": int(len(y)),
            "positives": n_pos,
            "cv_accuracy": cv_acc,
            "trained_at": datetime.utcnow().isoformat(),
        },
        GRAPH_FADE_PATH,
    )
    return {
        "status": "trained",
        "samples": int(len(y)),
        "positives": n_pos,
        "cv_accuracy": cv_acc,
        "model_path": GRAPH_FADE_PATH,
    }


def _assign_node_roles(nodes, links, guild_ids):
    """Cluster nodes into collaboration roles via KMeans over graph + UserBehaviorState."""
    if not nodes:
        return
    deg = defaultdict(float)
    aff_sum = defaultdict(list)
    init_vals = defaultdict(list)
    voice_cnt = defaultdict(int)
    for lk in links:
        w = float(lk.get("sample") or 1)
        s, t = lk["source"], lk["target"]
        deg[s] += w
        deg[t] += w
        if lk.get("affinity") is not None:
            aff_sum[s].append(float(lk["affinity"]))
            aff_sum[t].append(float(lk["affinity"]))
        if lk.get("init_share") is not None:
            init_vals[s].append(float(lk["init_share"]))
            init_vals[t].append(1.0 - float(lk["init_share"]))
        v = int(lk.get("voice") or 0)
        voice_cnt[s] += v
        voice_cnt[t] += v

    states = {
        row.discord_id: row
        for row in UserBehaviorState.query.filter(
            UserBehaviorState.guild_id.in_([str(g) for g in guild_ids])
        ).all()
    } if guild_ids else {}

    vecs = []
    for n in nodes:
        nid = n["id"]
        st = states.get(nid)
        vecs.append(
            [
                math.log1p(deg[nid]),
                float(n.get("betweenness") or 0.0),
                float(np.mean(aff_sum[nid])) if aff_sum[nid] else 0.0,
                float(np.mean(init_vals[nid])) if init_vals[nid] else 0.5,
                math.log1p(voice_cnt[nid]),
                math.log1p(st.lifetime_messages or 0) if st else 0.0,
            ]
        )

    k = min(4, len(nodes))
    if len(nodes) < 4 or len({tuple(v) for v in vecs}) < 2:
        for n in nodes:
            bc = float(n.get("betweenness") or 0.0)
            n["collab_role"] = "Bridge Hub" if bc >= 0.25 else "Collaborator"
            n["collab_cluster"] = 0
        return

    X = StandardScaler().fit_transform(np.array(vecs, dtype=float))
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X)

    # Map cluster ids deterministically to meaningful names
    cluster_stats = {}
    for cid in range(k):
        idx = [i for i, lbl in enumerate(labels) if lbl == cid]
        cluster_stats[cid] = {
            "deg": float(np.mean([vecs[i][0] for i in idx])),
            "bc": float(np.mean([vecs[i][1] for i in idx])),
            "init": float(np.mean([vecs[i][3] for i in idx])),
        }
    hub_cid = max(cluster_stats, key=lambda c: cluster_stats[c]["bc"] * 2.0 + cluster_stats[c]["deg"])
    periph_cid = min((c for c in cluster_stats if c != hub_cid), key=lambda c: cluster_stats[c]["deg"]) if k > 1 else hub_cid
    remaining = [c for c in cluster_stats if c not in (hub_cid, periph_cid)]
    role_map = {hub_cid: "Bridge Hub"}
    if periph_cid != hub_cid:
        role_map[periph_cid] = "Peripheral"
    if remaining:
        init_cid = max(remaining, key=lambda c: cluster_stats[c]["init"])
        role_map[init_cid] = "Frequent Initiator"
        for c in remaining:
            if c not in role_map:
                role_map[c] = "Core Collaborator"

    for n, lbl in zip(nodes, labels):
        cid = int(lbl)
        n["collab_cluster"] = cid
        n["collab_role"] = role_map.get(cid, "Collaborator")


def enrich_interaction_graph(guild_ids, nodes, links):
    """Attach node role clusters, PairLifetime shift flags, and fade risk in place."""
    if not nodes or not links:
        return {"roles_assigned": False, "fade_model_active": False}

    _assign_node_roles(nodes, links, guild_ids)

    g_strs = [str(g) for g in guild_ids] if guild_ids else []
    lt_map = defaultdict(list)
    if g_strs:
        for lt in PairLifetime.query.filter(PairLifetime.guild_id.in_(g_strs)).all():
            pair_key = tuple(sorted((lt.pinger_id, lt.pingee_id)))
            lt_map[pair_key].append(lt)

    fade_bundle = joblib.load(GRAPH_FADE_PATH) if os.path.exists(GRAPH_FADE_PATH) else None
    fade_pipe = fade_bundle.get("pipeline") if isinstance(fade_bundle, dict) else None

    for lk in links:
        pair_key = tuple(sorted((lk["source"], lk["target"])))
        lts = lt_map.get(pair_key, [])
        sample = float(lk.get("sample") or 0.0)
        resp_min = lk.get("resp_min")
        aff = float(lk.get("affinity") or 0.0)

        # Pairwise shift vs 6-month PairLifetime EWMA baseline
        shift_label = "Steady"
        shift_score = 0.0
        if lts:
            ewma_w = max([float(x.decayed_edge_weight or 0.0) for x in lts] or [0.0])
            ewma_resp_vals = [float(x.ewma_median_response_minutes) for x in lts if x.ewma_median_response_minutes is not None]
            peak_aff_vals = [float(x.peak_affinity) for x in lts if x.peak_affinity is not None]
            if ewma_resp_vals and resp_min is not None:
                base_r = max(float(np.mean(ewma_resp_vals)), 1.0)
                ratio = float(resp_min) / base_r
                if ratio >= 2.0 and resp_min >= 10:
                    shift_label = "Latency Shift"
                    shift_score = min(1.0, (ratio - 1.0) / 3.0)
            if shift_label == "Steady" and peak_aff_vals:
                peak_a = max(peak_aff_vals)
                if peak_a - aff >= 0.25:
                    shift_label = "Cooling vs. Norm"
                    shift_score = min(1.0, (peak_a - aff) / 0.5)
            if shift_label == "Steady" and ewma_w <= 2.0 and sample >= 12:
                shift_label = "New Surge"
                shift_score = min(1.0, sample / 30.0)

        lk["shift_label"] = shift_label
        lk["shift_score"] = round(shift_score, 3)

        # Supervised fade risk probability
        fade_risk = None
        if fade_pipe is not None:
            ret_vals = [float(x.ewma_return_rate) for x in lts if x.ewma_return_rate is not None]
            ret_rate = float(np.mean(ret_vals)) if ret_vals else 0.5
            peak_a = max([float(x.peak_affinity) for x in lts if x.peak_affinity is not None], default=aff)
            vec = np.array(
                [
                    [
                        math.log1p(sample),
                        aff,
                        ret_rate,
                        math.log1p(float(resp_min or 0.0)),
                        math.log1p(float(lk.get("conversations") or 0.0)),
                        aff - peak_a,
                    ]
                ],
                dtype=float,
            )
            try:
                fade_risk = round(float(fade_pipe.predict_proba(vec)[0][1]), 3)
            except Exception:
                fade_risk = None
        lk["fade_risk"] = fade_risk

    return {
        "roles_assigned": True,
        "fade_model_active": fade_pipe is not None,
    }
