import os

import matplotlib.pyplot as plt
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

def _positions_to_plot(max_display_pos: int):
    base_positions = [0, 1, 2, 3]
    additional_positions = list(range(5, min(max_display_pos, 64), 10))
    positions = sorted(set(base_positions + additional_positions))
    return [p for p in positions if p < max_display_pos]


def fig11_1(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = "positionwise_cosine_similarity_layerwise",
    rm_bos: bool = False,
):
    if rm_bos and model_info["wrapper"] != "llama":
        print(f"{model_info['wrapper']}Wrapper: {model_info['wrapper']} has no bos token, disable_bos is ignored")
        rm_bos = False
    if rm_bos:
        output_dir = f"{output_dir}_no_bos"

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    num_layers = wrapper_obj.model.config.num_hidden_layers
    hidden_size = wrapper_obj.model.config.hidden_size

    all_layers = []
    for i in range(num_layers + 1):
        all_layers.append(i)
        if i < num_layers:
            all_layers.append(i + 0.5)
    all_layers.sort()

    positions_to_plot = _positions_to_plot(max_seq_len)
    pos_sums = {
        layer: {pos: torch.zeros(hidden_size) for pos in positions_to_plot}
        for layer in all_layers
    }
    pos_counts = {layer: {pos: 0 for pos in positions_to_plot} for layer in all_layers}

    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Pass 1: Position means",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            hidden_states = wrapper_obj.get_layer_activations(text, disable_bos=rm_bos)
            pre_mlp_hidden_states = wrapper_obj.get_pre_mlp_hidden_states(
                text,
                apply_norm=False,
                disable_bos=rm_bos,
            )

            seq_len = hidden_states[0].shape[1]
            for layer_idx in all_layers:
                if layer_idx == int(layer_idx):
                    int_idx = int(layer_idx)
                    if int_idx >= len(hidden_states):
                        continue
                    layer_hidden = hidden_states[int_idx][0]
                else:
                    int_idx = int(layer_idx)
                    if int_idx >= len(pre_mlp_hidden_states):
                        continue
                    layer_hidden = pre_mlp_hidden_states[int_idx][0]

                for pos in positions_to_plot:
                    if pos >= seq_len:
                        continue
                    pos_sums[layer_idx][pos] += layer_hidden[pos, :].detach().cpu()
                    pos_counts[layer_idx][pos] += 1

            del hidden_states, pre_mlp_hidden_states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pos_means = {layer: {} for layer in all_layers}
    for layer_idx in all_layers:
        for pos in positions_to_plot:
            if pos_counts[layer_idx][pos] > 0:
                pos_means[layer_idx][pos] = (
                    pos_sums[layer_idx][pos] / pos_counts[layer_idx][pos]
                )
            else:
                pos_means[layer_idx][pos] = None

    cos_sums = {layer: {pos: 0.0 for pos in positions_to_plot} for layer in all_layers}
    cos_counts = {layer: {pos: 0 for pos in positions_to_plot} for layer in all_layers}

    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Pass 2: Position similarities",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            hidden_states = wrapper_obj.get_layer_activations(text, disable_bos=rm_bos)
            pre_mlp_hidden_states = wrapper_obj.get_pre_mlp_hidden_states(
                text,
                apply_norm=False,
                disable_bos=rm_bos,
            )

            seq_len = hidden_states[0].shape[1]
            for layer_idx in all_layers:
                if layer_idx == int(layer_idx):
                    int_idx = int(layer_idx)
                    if int_idx >= len(hidden_states):
                        continue
                    layer_hidden = hidden_states[int_idx][0]
                else:
                    int_idx = int(layer_idx)
                    if int_idx >= len(pre_mlp_hidden_states):
                        continue
                    layer_hidden = pre_mlp_hidden_states[int_idx][0]

                for pos in positions_to_plot:
                    if pos >= seq_len:
                        continue
                    pos_mean = pos_means[layer_idx][pos]
                    if pos_mean is None:
                        continue
                    mean_vec = pos_mean.float()
                    mean_norm = torch.norm(mean_vec)
                    if mean_norm == 0:
                        continue
                    vec = layer_hidden[pos, :].detach().cpu().float()
                    vec_norm = torch.norm(vec)
                    if vec_norm == 0:
                        continue
                    cos_sim = torch.dot(mean_vec, vec).item() / (
                        mean_norm.item() * vec_norm.item()
                    )
                    cos_sums[layer_idx][pos] += cos_sim
                    cos_counts[layer_idx][pos] += 1

            del hidden_states, pre_mlp_hidden_states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    valid_positions = [
        pos for pos in positions_to_plot
        if any(cos_counts[layer][pos] > 0 for layer in all_layers)
    ]

    layer_to_index = {layer: idx for idx, layer in enumerate(all_layers)}
    similarities = {pos: [np.nan] * len(all_layers) for pos in valid_positions}

    for layer_idx in all_layers:
        for pos in valid_positions:
            if cos_counts[layer_idx][pos] == 0:
                continue
            similarities[pos][layer_to_index[layer_idx]] = (
                cos_sums[layer_idx][pos] / cos_counts[layer_idx][pos]
            )

    fig, ax = plt.subplots(figsize=(16, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(valid_positions)))

    for idx, pos in enumerate(valid_positions):
        color = "red" if pos == 0 else colors[idx]
        ax.plot(
            all_layers,
            similarities[pos],
            "-o",
            label=f"Position {pos}",
            color=color,
            linewidth=1.5,
            alpha=0.9,
            markersize=3,
        )

    ax.set_xlabel("Layer Index", fontsize=24)
    ax.set_ylabel("Cosine Similarity", fontsize=24)
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=18)

    ax.grid(False)
    ax.set_axisbelow(True)
    for layer in all_layers:
        if layer % 1 == 0.5:
            ax.axvline(layer, color="0.8", linestyle="--", linewidth=1, zorder=0)
        else:
            ax.axvline(layer, color="0.85", linestyle="-", linewidth=1, zorder=0)

    ax.set_xticks(all_layers)
    ax.tick_params(axis="x", rotation=90, labelsize=7)

    plt.tight_layout()

    save_path = os.path.join(
        output_dir,
        model_name,
        "positionwise_cosine_similarity_layerwise.pdf",
    )
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.close()

    return {
        "model_name": model_name,
        "positions": valid_positions,
        "layers": all_layers,
        "output_path": save_path,
    }
