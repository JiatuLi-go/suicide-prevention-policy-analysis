"""Check archived inputs and reproduce reported summaries without refitting."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
from random import Random


SETTINGS = json.loads(Path(__file__).with_name("model_settings.json").read_text(encoding="utf-8"))


def read(data, name):
    import pandas as pd

    return pd.read_csv(data / f"{name}.csv", encoding="utf-8-sig", float_precision="round_trip")


def verify(data):
    import numpy as np

    hashes = json.loads((data / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        with (data / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect SHA-256: {name}")
    chunks = read(data, "chunks")
    ids = chunks["chunk_id"]
    x = np.load(data / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    if not ids.is_unique or x.shape != (11691, 768) or x.dtype != np.float32:
        raise ValueError("Unexpected archive dimensions.")
    for name in ("embedding_index", "selected_assignments", "coarse_assignments",
                 "fine_assignments", "supplementary_scores"):
        if not read(data, name)["chunk_id"].equals(ids):
            raise ValueError(f"Block ID order differs in {name}.")
    selected = read(data, "selected_assignments")["topic_nr"]
    fine = read(data, "fine_assignments")["k52_topic_nr"]
    if set(selected) != set(range(-1, 51)) or (selected == -1).sum() != 283 or not selected.equals(fine):
        raise ValueError("Final partition differs from the selected 51-topic allocation.")
    print("Inputs verified: 11,691 aligned blocks; 51 substantive topics; 283 unassigned.")


def coherence(keywords, model_path):
    from itertools import chain

    import numpy as np
    from sentence_transformers import SentenceTransformer

    cols = [f"K{i}" for i in range(1, 11)]
    words = [[item for item in row if isinstance(item, str) and item.strip()]
             for row in keywords[cols].itertuples(index=False, name=None)]
    vocabulary = sorted(set(chain.from_iterable(words)))
    encoder = SentenceTransformer(str(model_path), device="cpu", local_files_only=True)
    embeddings = encoder.encode(vocabulary, convert_to_numpy=True, normalize_embeddings=True)
    lookup = dict(zip(vocabulary, embeddings))
    return [float(np.mean([lookup[a] @ lookup[b] for a, b in combinations(row, 2)]))
            if len(row) > 1 else np.nan for row in words]


def selection(data, out, encoder):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import adjusted_rand_score

    out.mkdir(parents=True, exist_ok=False)
    for stage in ("coarse", "fine"):
        labels = read(data, f"{stage}_assignments")
        keywords = read(data, f"{stage}_keywords")
        if encoder:
            keywords["keyword_coherence"] = coherence(keywords, encoder)
        keywords.to_csv(out / f"{stage}_topic_keywords.csv", index=False)
        targets = SETTINGS[f"{stage}_targets"]
        candidate_labels = {k: labels[f"k{k}_topic_nr"].to_numpy(dtype=int) for k in targets}
        report = []
        for k, label in candidate_labels.items():
            values = keywords.loc[keywords.target_k == k, "keyword_coherence"]
            if values.empty:
                raise ValueError(f"Missing topic keyword coherence for k={k}.")
            report.append([k, len(set(label) - {-1}), values.mean(), values.median(),
                           values.quantile(.25), values.quantile(.75), float((label >= 0).mean())])
        report = pd.DataFrame(report, columns=["k", "substantive_topics", "keyword_coherence_mean",
                              "keyword_coherence_median", "keyword_coherence_q1", "keyword_coherence_q3", "assigned_share"])
        report.to_csv(out / f"{stage}_candidate_comparison.csv", index=False)

        pairs = []
        for left, right in combinations(targets, 2):
            a, b = candidate_labels[left], candidate_labels[right]
            both = (a >= 0) & (b >= 0)
            pairs.append([left, right, adjusted_rand_score(a, b),
                          adjusted_rand_score(a[both], b[both]) if both.any() else np.nan,
                          int(both.sum())])
        pd.DataFrame(pairs, columns=["left_k", "right_k", "ari_all", "ari_both_assigned",
                    "joint_assigned_chunks"]).to_csv(out / f"{stage}_pairwise_ari.csv", index=False)



def countries(data, out):
    import pandas as pd

    out.mkdir(parents=True, exist_ok=False)
    chunks = read(data, "chunks")[["chunk_id", "iso3"]]
    labels = read(data, "selected_assignments")
    joined = chunks.merge(labels, on="chunk_id", validate="one_to_one")
    if len(joined) != len(chunks) or len(joined) != len(labels):
        raise ValueError("Final topic rows do not cover the full corpus.")
    counts = pd.crosstab(joined.iso3, joined.topic_nr).reindex(columns=range(-1, 51), fill_value=0)
    all_shares = counts.div(counts.sum(axis=1), axis=0)
    assigned = counts.drop(columns=-1)
    assigned_shares = assigned.div(assigned.sum(axis=1), axis=0)
    for name, table in (("counts", counts), ("all_shares", all_shares),
                        ("assigned_shares", assigned_shares)):
        table.to_csv(out / f"country_topic_{name}.csv")
    summary = pd.DataFrame({
        "country_equal_mean": all_shares.mean(), "country_median": all_shares.median(),
        "country_q1": all_shares.quantile(.25), "country_q3": all_shares.quantile(.75),
        "country_coverage": (counts > 0).sum(axis=0),
        "corpus_weighted_share": counts.sum(axis=0) / counts.to_numpy().sum()
    })
    summary.to_csv(out / "country_equal_topic_summary.csv", index_label="topic_nr")


def draw_review_ids(scores):
    import numpy as np
    import pandas as pd

    groups = [[], [], []]
    cuts = np.array(SETTINGS["supplementary_thresholds"], dtype=np.float32)
    for row in scores.sort_values("chunk_id").to_dict("records"):
        if row["before_topic_nr"] == -1:
            score = np.float32(row["maximum_cosine"])
            band = int(np.searchsorted(cuts, score, side="right")) - 1
            if band >= 0:
                groups[band].append(row)
    rng = Random(SETTINGS["expert_draw_seed"])
    result = []
    for band, population in enumerate(groups):
        chosen = []
        used = {key: set() for key in ("chunk_id", "iso3", "nearest_topic_nr")}

        def draw(candidates):
            candidates = [r for r in candidates if r["chunk_id"] not in used["chunk_id"]]
            for key in ("iso3", "nearest_topic_nr"):
                new = [r for r in candidates if r[key] not in used[key]]
                if new:
                    candidates = new
            item = rng.choice(candidates)
            chosen.append(item)
            for key in used:
                used[key].add(item[key])

        english = [r for r in population if r["language_code"] == "en"]
        other = [r for r in population if r["language_code"] != "en"]
        languages = sorted({r["language_code"] for r in other})
        for language in rng.sample(languages, min(8, len(languages))):
            draw([r for r in other if r["language_code"] == language])
        while len(chosen) < 8:
            draw(other)
        for _ in range(12):
            draw(english)
        result.extend((band, r["chunk_id"], r["nearest_topic_nr"]) for r in chosen)
    Random(SETTINGS["expert_order_seed"]).shuffle(result)
    return pd.DataFrame(result, columns=["score_band_index", "chunk_id", "nearest_topic_nr"])


def thresholds(data, out):
    import numpy as np
    import pandas as pd

    out.mkdir(parents=True, exist_ok=False)
    scores = read(data, "supplementary_scores")
    before = scores.before_topic_nr.to_numpy(dtype=int)
    nearest = scores.nearest_topic_nr.to_numpy(dtype=int)
    cosine = scores.maximum_cosine.to_numpy(dtype=np.float32)
    noise = before == -1
    columns = scores[["chunk_id"]].copy()
    groups = []
    for threshold in SETTINGS["supplementary_thresholds"]:
        selected = noise & (cosine >= np.float32(threshold))
        label = np.where(selected, nearest, before)
        if threshold == .40 and not np.array_equal(label, scores.t040_topic_nr.to_numpy()):
            raise ValueError("Stored supplementary 0.40 labels do not replay.")
        assigned = int((label >= 0).sum())
        country_equal = pd.Series(label >= 0).groupby(scores.iso3).mean().mean()
        groups.append([threshold, int(selected.sum()), assigned, len(label) - assigned,
                       assigned / len(label), country_equal])
        columns[f"t{threshold:.2f}_topic_nr"] = label
    pd.DataFrame(groups, columns=["threshold", "reassigned", "assigned", "unassigned",
                                  "corpus_weighted_assigned_share", "country_equal_assigned_share"]
                 ).to_csv(out / "supplementary_threshold_comparison.csv", index=False)
    columns.to_csv(out / "supplementary_threshold_assignments.csv", index=False)
    draw_review_ids(scores).to_csv(out / "expert_review_sample_ids.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "selection", "countries", "thresholds"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--encoder", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        verify(args.data)
    elif args.out is None:
        parser.error("--out is required for results")
    elif args.mode == "selection":
        selection(args.data, args.out, args.encoder)
    elif args.mode == "countries":
        countries(args.data, args.out)
    else:
        thresholds(args.data, args.out)


if __name__ == "__main__":
    main()
