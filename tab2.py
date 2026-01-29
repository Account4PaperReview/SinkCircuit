import os

import numpy as np
from transformers import AutoTokenizer
from tqdm import tqdm

from data import read_in_batches


def _count_repeated_ngrams(token_ids, n_values):
    totals = {n: 0 for n in n_values}
    repeats = {n: 0 for n in n_values}

    seq_len = len(token_ids)
    if seq_len == 0:
        return totals, repeats

    tokens = np.asarray(token_ids)

    for n in n_values:
        if seq_len >= n:
            totals[n] = seq_len - n + 1

    if seq_len == 1:
        return totals, repeats

    change_points = np.flatnonzero(tokens[1:] != tokens[:-1]) + 1
    run_starts = np.concatenate(([0], change_points))
    run_ends = np.concatenate((change_points, [seq_len]))
    run_lengths = run_ends - run_starts

    repeats_2 = 0
    if 2 in n_values:
        repeats_2 = np.maximum(run_lengths - 1, 0).sum()
        repeats[2] = repeats_2
    if repeats_2 == 0:
        return totals, repeats
    if 3 in n_values:
        repeats_3 = np.maximum(run_lengths - 2, 0).sum()
        repeats[3] = repeats_3
        if repeats_3 == 0:
            return totals, repeats
    if 4 in n_values:
        repeats[4] = np.maximum(run_lengths - 3, 0).sum()

    return totals, repeats


def tab2(
    model_info: dict,
    data_path: str = None,
    batch_size: int = 64,
    field: str = "text",
):
    if data_path is None:
        import load_privacy

        data_path = os.environ["default_data"]

    model_name = model_info["model_name"]
    model_path = model_info["model_path"]

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    n_values = [2, 3, 4]
    total_ngrams = {n: 0 for n in n_values}
    repeated_ngrams = {n: 0 for n in n_values}

    for batch_idx, texts in tqdm(
        enumerate(read_in_batches(data_path, batch_size, field)),
    ):
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
        )
        for token_ids in encoded["input_ids"]:
            totals, repeats = _count_repeated_ngrams(token_ids, n_values)
            for n in n_values:
                total_ngrams[n] += totals[n]
                repeated_ngrams[n] += repeats[n]

    ratios = {
        n: (repeated_ngrams[n] / total_ngrams[n] if total_ngrams[n] else 0.0)
        for n in n_values
    }

    print(f"\n{model_name} repeated-token ngram ratios")
    for n in n_values:
        print(
            f"n={n}: ratio={ratios[n]:.6f} "
            f"(repeated={repeated_ngrams[n]}, total={total_ngrams[n]})"
        )

    return {
        "model_name": model_name,
        "n_values": n_values,
        "repeated_ngrams": repeated_ngrams,
        "total_ngrams": total_ngrams,
        "ratios": ratios,
    }

if __name__ == "__main__":

    import load_privacy
    data_path = os.environ.get("default_data", None)
    if data_path is None:
        raise ValueError("default_data is not set, please set it in privacy.json, make sure to run download_fineweb_edu_10b.sh first")

    model_infos = [
        {
            "model_name": "Llama-3.2-1B-Instruct",
            "model_path": "meta-llama/Llama-3.2-1B-Instruct",
        },
        {
            "model_name": "Mistral-7B-Instruct",
            "model_path": "mistralai/Mistral-7B-Instruct-v0.3",
        },
        {
            "model_name": "Qwen3-4B(-Instruct)",
            "model_path": "Qwen/Qwen3-4B",
        },
    ]

    for model_info in model_infos:
        print(tab2(model_info, data_path=data_path))