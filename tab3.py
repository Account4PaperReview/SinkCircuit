import csv
import os

import numpy as np
import torch
from tqdm import tqdm

from data import read_in_batches
from model import LlamaWrapper, QwenWrapper, NeoxWrapper, OptWrapper, Olmo3Wrapper

wrapper_map = {
    "llama": LlamaWrapper,
    "qwen": QwenWrapper,
    "pythia": NeoxWrapper,
    "opt": OptWrapper,
    "olmo3": Olmo3Wrapper,
}

def tab3(
    model_info: dict,
    data_path: str = None,
    batch_size: int = 64,
    batch_cnt: int = 16,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = "attn_output_l2_norm",
    rm_bos: bool = True,
):
    if data_path is None:
        import load_privacy

        data_path = os.environ["default_data"]

    if rm_bos and model_info["wrapper"] != "llama":
        print(f"{model_info['wrapper']}Wrapper: {model_info['wrapper']} has no bos token, disable_bos is ignored")
        rm_bos = False

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    print(f"[Tab3 - First Attn Output L2 Norm] Model: {model_name}")
    print(f"Max seq len: {max_seq_len}")

    l2_sums = np.zeros(max_seq_len, dtype=np.float64)
    l2_counts = np.zeros(max_seq_len, dtype=np.int64)

    total_samples = 0
    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Processing batches",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            _, attn_outputs = wrapper_obj.get_attn_output(text, disable_bos=rm_bos)
            if not attn_outputs:
                continue
            attn_out = attn_outputs[0].squeeze(0)
            seq_len = attn_out.shape[0]
            l2_vals = torch.norm(attn_out, p=2, dim=-1).detach().cpu().numpy()

            l2_sums[:seq_len] += l2_vals
            l2_counts[:seq_len] += 1
            total_samples += 1

            del attn_outputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if l2_counts.any():
        max_valid_pos = int(np.where(l2_counts > 0)[0].max()) + 1
    else:
        max_valid_pos = 0

    save_path = os.path.join(
        output_dir,
        model_name,
        f"attn_output_l2_norm.csv",
    )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["position", "mean_l2"])
        for pos in range(max_valid_pos):
            mean_l2 = l2_sums[pos] / l2_counts[pos] if l2_counts[pos] > 0 else 0.0
            writer.writerow([pos, f"{mean_l2:.8f}"])

    print(f"Wrote {save_path} (samples={total_samples})")
    return {
        "model_name": model_name,
        "save_path": save_path,
        "total_samples": total_samples,
        "max_valid_pos": max_valid_pos,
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
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
        },
        {
            "model_name": "Llama-3.2-3B-Instruct",
            "model_path": "meta-llama/Llama-3.2-3B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
        },
        {
            "model_name": "Llama-3.1-8B-Instruct",
            "model_path": "meta-llama/Llama-3.1-8B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
        },
    ]
    for model_info in model_infos:
        print(tab3(model_info, data_path=data_path))