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

class LayerHeadAttentionScoreAggregator:
    """
    Aggregate attention scores across variable-length texts, split by layer/head.
    Only layers <= max_layer_idx are tracked.
    """

    def __init__(self, max_seq_len: int, max_layer_idx: float, num_heads: int):
        self.max_seq_len = max_seq_len
        self.max_layer_idx = max_layer_idx
        self.num_layers = int(max_layer_idx) + 1
        self.num_heads = num_heads

        self.attn_sum = np.zeros(
            (self.num_layers, num_heads, max_seq_len, max_seq_len),
            dtype=np.float64,
        )
        self.count = np.zeros((max_seq_len, max_seq_len), dtype=np.int64)
        self.sample_count = 0

    def add_sample(self, layer_attn_scores: list):
        seq_len = layer_attn_scores[0].shape[-1]

        for layer_idx, attn_scores in enumerate(layer_attn_scores):
            if layer_idx >= self.num_layers:
                break
            attn_np = attn_scores.squeeze(0).cpu().numpy()
            self.attn_sum[layer_idx, :, :seq_len, :seq_len] += attn_np

        mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool))
        self.count[:seq_len, :seq_len] += mask.numpy().astype(np.int64)
        self.sample_count += 1

    def get_mean_attention(self):
        count_safe = np.maximum(self.count, 1)
        mean_attn = self.attn_sum / count_safe[np.newaxis, np.newaxis, :, :]
        return mean_attn, self.count


class LayerWiseCombinedHiddenStateAggregator:
    """
    Aggregate hidden states and pre-MLP hidden states across texts by layer/position.
    Pre-MLP hidden states are treated as layer i+0.5.
    """

    def __init__(self, max_seq_len: int, num_int_layers: int, num_half_layers: int):
        self.max_seq_len = max_seq_len
        self.num_int_layers = num_int_layers
        self.num_half_layers = num_half_layers

        self.all_layers = []
        for i in range(num_int_layers):
            self.all_layers.append(i)
        for i in range(num_half_layers):
            self.all_layers.append(i + 0.5)
        self.all_layers.sort()

        self.layer_pos_l2norms = {
            layer: {pos: [] for pos in range(max_seq_len)} for layer in self.all_layers
        }

        self.pos_counts = np.zeros(max_seq_len, dtype=np.int64)
        self.sample_count = 0

    def add_sample(self, hidden_states: tuple, pre_mlp_hidden_states: list):
        seq_len = hidden_states[0].shape[1]

        for layer_idx, hs in enumerate(hidden_states):
            hs = hs.squeeze(0).float()
            for pos in range(seq_len):
                l2norm = torch.norm(hs[pos, :], p=2).item()
                self.layer_pos_l2norms[layer_idx][pos].append(l2norm)

        for layer_idx, hs in enumerate(pre_mlp_hidden_states):
            hs = hs.squeeze(0).float()
            half_layer = layer_idx + 0.5
            for pos in range(seq_len):
                l2norm = torch.norm(hs[pos, :], p=2).item()
                self.layer_pos_l2norms[half_layer][pos].append(l2norm)

        self.pos_counts[:seq_len] += 1
        self.sample_count += 1

    def get_stats(self):
        return self.layer_pos_l2norms

    def get_all_layers(self):
        return self.all_layers


def plot_layerwise_combined_l2norm(
    layer_pos_l2norms: dict,
    all_layers: list,
    max_display_pos: int,
    title: str = "L2 Norm by Layer (Combined)",
    save_path: str = None,
    positions_to_plot: list = None,
    circle_layers: list = None,
    p1_circle_layers: list = None,
):
    if positions_to_plot is None:
        base_positions = [0, 1, 2, 3]
        additional_positions = list(range(5, min(max_display_pos, 64), 10))
        positions_to_plot = sorted(set(base_positions + additional_positions))
        positions_to_plot = [p for p in positions_to_plot if p < max_display_pos]

    mean_l2norms = {}
    for pos in positions_to_plot:
        mean_l2norms[pos] = []
        for layer in all_layers:
            if len(layer_pos_l2norms[layer][pos]) > 0:
                mean_l2norms[pos].append(np.mean(layer_pos_l2norms[layer][pos]))
            else:
                mean_l2norms[pos].append(np.nan)

    fig, ax = plt.subplots(figsize=(16, 8))

    colors = plt.cm.viridis(np.linspace(0, 1, len(positions_to_plot)))

    for idx, pos in enumerate(positions_to_plot):
        label = f"Position {pos}" if pos > 0 else "Position 0"
        linewidth = 2.5 if pos == 0 else 1.5
        alpha = 1.0 if pos == 0 else 0.8
        color = "red" if pos == 0 else colors[idx]

        ax.plot(
            all_layers,
            mean_l2norms[pos],
            "-o",
            label=label,
            color=color,
            linewidth=linewidth,
            alpha=alpha,
            markersize=3,
        )

    for layer_idx in circle_layers:
        if 0 <= layer_idx < len(all_layers):
            x_val = all_layers[layer_idx]
            y_val = mean_l2norms[0][layer_idx]
            ax.plot(
                x_val,
                y_val,
                marker="o",
                markersize=25,
                markerfacecolor="none",
                markeredgecolor="black",
                linestyle="None",
            )

    for layer_idx in p1_circle_layers:
        if 0 <= layer_idx < len(all_layers):
            x_val = all_layers[layer_idx]
            y_val = mean_l2norms[1][layer_idx]
            ax.plot(
                x_val,
                y_val,
                marker="o",
                markersize=25,
                markerfacecolor="none",
                markeredgecolor="black",
                linestyle="None",
            )

    ax.set_xlabel(
        "Layer Index",
        fontsize=24,
    )
    ax.set_ylabel("$\ell_2$ Norm", fontsize=24)
    # ax.set_title(title, fontsize=14)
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

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def plot_layer_attention_heatmap(
    attn_matrix: np.ndarray,
    count_matrix: np.ndarray,
    layer_idx: int,
    model_name: str,
    total_samples: int,
    num_heads: int,
    save_path: str = None,
    max_display_len: int = None,
):
    if max_display_len is None:
        valid_mask = count_matrix > 0
        if valid_mask.any():
            max_display_len = max(
                np.where(valid_mask)[0].max() + 1,
                np.where(valid_mask)[1].max() + 1,
            )
        else:
            max_display_len = attn_matrix.shape[0]

    attn_display = attn_matrix[:max_display_len, :max_display_len]
    count_display = count_matrix[:max_display_len, :max_display_len]

    mask = np.triu(np.ones_like(attn_display, dtype=bool), k=1)

    fig, axes = plt.subplots(1, 1, figsize=(10, 8))

    ax1 = axes
    attn_masked = np.ma.masked_where(mask | (count_display == 0), attn_display)
    im1 = ax1.imshow(attn_masked, aspect="auto", cmap="viridis", origin="upper")
    ax1.set_xlabel("Key Position", fontsize=24)
    ax1.set_ylabel("Query Position", fontsize=24)
    # ax1.set_title(
    #     f"{model_name}\nLayer {layer_idx} (Heads Averaged)\n"
    #     f"Attention Scores (n={total_samples}, heads={num_heads})"
    # )
    plt.colorbar(im1, ax=ax1)

    # ax2 = axes[1]
    # count_masked = np.ma.masked_where(mask, count_display)
    # im2 = ax2.imshow(count_masked, aspect="auto", cmap="Blues", origin="upper")
    # ax2.set_xlabel("Key Position (j)")
    # ax2.set_ylabel("Query Position (i)")
    # ax2.set_title("Sample Count per Position")
    # plt.colorbar(im2, ax=ax2, label="Count")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def fig1_1(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = None,
    rm_bos: bool = False,
):
    """
    Plot per-layer attention heatmaps averaged across heads (layers <= exp2_layer_idx).
    Set rm_bos=True to remove BOS tokens where supported.
    """

    if output_dir is None:
        if rm_bos:
            output_dir = "./attention_heatmaps_per_layer_no_bos"
        else:
            output_dir = "./attention_heatmaps_per_layer"

    if rm_bos and model_info["wrapper"] not in ["llama"]:
        print(f"{model_info['wrapper']}Wrapper: {model_info['wrapper']} has no bos token, disable_bos is ignored")
        rm_bos = False

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    exp2_layer_idx = model_info_copy.pop("exp2_layer_idx")
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    num_layers = wrapper_obj.model.config.num_hidden_layers
    num_heads = wrapper_obj.model.config.num_attention_heads

    print("[Fig1_1 - Per Layer Attention Heatmaps (Heads Averaged)] Model:", model_name)
    print(f"Num layers: {num_layers}, Num heads: {num_heads}")
    print(f"Target layers: 0 to {int(exp2_layer_idx)} (exp2_layer_idx={exp2_layer_idx})")
    print(f"Max seq len: {max_seq_len}")

    aggregator = LayerHeadAttentionScoreAggregator(max_seq_len, min(exp2_layer_idx + 2, num_layers), num_heads)

    total_samples = 0
    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Processing batches",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            layer_qkv = wrapper_obj.get_layer_qkv(text, disable_bos=rm_bos)
            layer_attn_scores = wrapper_obj.get_layer_attn_scores(layer_qkv)

            aggregator.add_sample(layer_attn_scores)
            total_samples += 1

            del layer_qkv, layer_attn_scores
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Total samples processed: {total_samples}")

    mean_attn_all, count = aggregator.get_mean_attention()

    for layer_idx in range(aggregator.num_layers):
        attn_matrix = mean_attn_all[layer_idx, :, :, :].mean(axis=0)
        save_path = os.path.join(
            output_dir,
            model_name,
            f"layer{layer_idx}_attention.pdf",
        )

        plot_layer_attention_heatmap(
            attn_matrix,
            count,
            layer_idx,
            model_name,
            total_samples,
            num_heads,
            save_path=save_path,
        )

    print(f"All heatmaps saved to: {os.path.join(output_dir, model_name)}")
    return aggregator


def fig1_2(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = None,
    rm_bos: bool = False,
):
    """
    Plot L2 norms of hidden states and pre-MLP hidden states across layers.
    Set rm_bos=True to remove BOS tokens where supported.
    """

    if output_dir is None:
        if rm_bos:
            output_dir = "./combined_hidden_state_layerwise_no_bos"
        else:
            output_dir = "./combined_hidden_state_layerwise"

    if rm_bos and model_info["wrapper"] not in ["llama"]:
        print(f"{model_info['wrapper']}Wrapper: {model_info['wrapper']} has no bos token, disable_bos is ignored")
        rm_bos = False

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    circle_layers = model_info.get("circle_layers", [])
    p1_circle_layers = model_info.get("p1_circle_layers", [])
    if circle_layers and p1_circle_layers:
        raise ValueError("circle_layers and p1_circle_layers cannot both be non-empty.")
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    num_layers = wrapper_obj.model.config.num_hidden_layers
    hidden_size = wrapper_obj.model.config.hidden_size

    print(f"[Fig1_2 - Combined Hidden State Layer-wise] Model: {model_name}")
    print(f"Num layers: {num_layers}, Hidden size: {hidden_size}")
    print(f"Max seq len: {max_seq_len}")

    aggregator = LayerWiseCombinedHiddenStateAggregator(max_seq_len, num_layers + 1, num_layers)

    total_samples = 0
    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Processing batches (combined hidden layer-wise)",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            hidden_states = wrapper_obj.get_layer_activations(
                text,
                disable_bos=rm_bos,
            )
            pre_mlp_hidden_states = wrapper_obj.get_pre_mlp_hidden_states(
                text,
                apply_norm=False,
                disable_bos=rm_bos,
            )

            aggregator.add_sample(hidden_states, pre_mlp_hidden_states)
            total_samples += 1

            del hidden_states, pre_mlp_hidden_states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Total samples processed: {total_samples}")

    if aggregator.pos_counts.any():
        max_valid_pos = int(np.where(aggregator.pos_counts > 0)[0].max()) + 1
    else:
        max_valid_pos = max_seq_len
    max_display_pos = min(max_valid_pos, max_seq_len)

    layer_pos_l2norms = aggregator.get_stats()
    all_layers = aggregator.get_all_layers()

    plot_layerwise_combined_l2norm(
        layer_pos_l2norms,
        all_layers,
        max_display_pos,
        title=(
            f"{model_name} - Combined Hidden State L2 Norm (n={total_samples})\n"
            "(integer=hidden states, half-integer=pre-MLP hidden states, no norm)"
        ),
        save_path=os.path.join(
            output_dir,
            model_name,
            "combined_hidden_l2norm_layerwise.pdf",
        ),
        circle_layers=circle_layers,
        p1_circle_layers=p1_circle_layers,
    )

    print(f"Plot saved to: {os.path.join(output_dir, model_name)}")
    return aggregator
