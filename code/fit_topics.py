"""Encode processed policy blocks and fit the recorded BERTopic specifications."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path


SETTINGS = json.loads(Path(__file__).with_name("model_settings.json").read_text())


def fit(args):
    import numpy as np
    import pandas as pd
    import torch
    from bertopic import BERTopic
    from bertopic.representation import KeyBERTInspired
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sentence_transformers import SentenceTransformer
    from umap import UMAP

    chunks = pd.read_csv(args.data / "chunks.csv", encoding="utf-8-sig", keep_default_na=False)
    if not chunks["chunk_id"].is_unique or (chunks["text"] == "").any():
        raise ValueError("Chunk IDs must be unique and text must be nonempty.")
    if args.mode == "scan":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    with (args.encoder / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SETTINGS["encoder_model_safetensors_sha256"]:
            raise ValueError("Encoder weights do not match the archived weights.")
    encoder = SentenceTransformer(str(args.encoder), device=SETTINGS["device"], local_files_only=True)
    text = chunks["text"].tolist()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.mode == "encode":
        vectors = encoder.encode(text, show_progress_bar=True)
        if vectors.shape != (len(text), SETTINGS["embedding_dimensions"]) or vectors.dtype != np.float32:
            raise ValueError("Unexpected encoding dimensions or dtype.")
        np.save(args.out / "embeddings.npy", vectors)
        chunks[["chunk_id"]].to_csv(args.out / "embedding_index.csv", index=False)
        return

    vector_path = args.vectors or args.data / "embeddings.npy"
    index = pd.read_csv(vector_path.with_name("embedding_index.csv"), dtype=str)
    x = np.load(vector_path, allow_pickle=False)
    if (not index["chunk_id"].equals(chunks["chunk_id"])
            or x.shape != (len(text), SETTINGS["embedding_dimensions"])
            or x.dtype != np.float32 or not np.isfinite(x).all()):
        raise ValueError("Input vectors and text blocks do not align.")
    threshold = SETTINGS["reassignment_threshold"]
    target = SETTINGS["selected_target"]
    seeded = args.mode == "scan"
    umap = dict(SETTINGS["umap"])
    if seeded:
        umap.update(random_state=SETTINGS["scan_seed"], n_jobs=1)
    representation = None if seeded else KeyBERTInspired()
    base = BERTopic(
        embedding_model=encoder, language="multilingual",
        nr_topics=None if seeded else target,
        umap_model=UMAP(**umap), hdbscan_model=HDBSCAN(**SETTINGS["hdbscan"]),
        representation_model=representation,
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=SETTINGS["reduce_frequent_words"]),
    )
    base.fit_transform(text, embeddings=x)

    def reassign(model):
        initial = np.asarray(model.topics_, dtype=int)
        if not (initial == -1).any():
            return initial, initial.copy()
        model._create_topic_vectors()
        labels = np.asarray(model.reduce_outliers(
            text, initial.tolist(), strategy="embeddings", embeddings=x, threshold=threshold
        ), dtype=int)
        if not np.array_equal(initial[initial >= 0], labels[initial >= 0]):
            raise ValueError("Unexpected change to an initially assigned block.")
        return initial, labels

    if not seeded:
        initial, proposed = reassign(base)
        labels = initial
        if (proposed == -1).sum() < (initial == -1).sum():
            base.update_topics(text, topics=proposed.tolist(), representation_model=representation,
                               ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True))
            labels = np.asarray(base.topics_, dtype=int)
        chunks[["chunk_id"]].assign(before_topic_nr=initial, topic_nr=labels).to_csv(
            args.out / "fresh_fit_assignments.csv", index=False)
        base.get_topic_info().to_csv(args.out / "fresh_fit_topic_info.csv", index=False)
        return

    archived = pd.read_csv(args.data / "selected_assignments.csv")
    if not archived["chunk_id"].equals(chunks["chunk_id"]):
        raise ValueError("Archived selected labels are not aligned.")
    grid = sorted(set(SETTINGS["coarse_targets"] + SETTINGS["fine_targets"]) - {target})
    partitions = {target: archived["topic_nr"].to_numpy(dtype=int)}
    keywords = {}
    initial = np.asarray(base.topics_, dtype=int)
    for k in grid:
        memo = {id(obj): obj for obj in (base.embedding_model, base.umap_model, base.hdbscan_model)}
        model = copy.deepcopy(base, memo)
        model.representation_model = KeyBERTInspired()
        model.reduce_topics(text, nr_topics=k)
        before, labels = reassign(model)
        if not np.array_equal(before == -1, initial == -1):
            raise ValueError("Topic reduction changed which blocks were initially unassigned.")
        if len(set(labels) - {-1}) != k - int((initial == -1).any()):
            raise ValueError(f"Could not reach requested candidate size {k} by reduction.")
        partitions[k] = labels
        keywords[k] = {i: model.get_topic(i)[:10] for i in sorted(set(labels) - {-1})}
    for name in ("coarse", "fine"):
        table = chunks[["chunk_id"]].copy()
        for k in SETTINGS[f"{name}_targets"]:
            table[f"k{k}_topic_nr"] = partitions[k]
        table.to_csv(args.out / f"{name}_assignments.csv", index=False)
    (args.out / "scan_keywords.json").write_text(json.dumps(keywords, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["encode", "scan", "selected-spec"])
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--encoder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vectors", type=Path)
    fit(parser.parse_args())


if __name__ == "__main__":
    main()
