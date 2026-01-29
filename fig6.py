import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from tqdm import tqdm

from data import read_in_batches
from fig1 import LayerHeadAttentionScoreAggregator
from model import LlamaWrapper, QwenWrapper, NeoxWrapper, OptWrapper, Olmo3Wrapper

wrapper_map = {
    "llama": LlamaWrapper,
    "qwen": QwenWrapper,
    "pythia": NeoxWrapper,
    "opt": OptWrapper,
    "olmo3": Olmo3Wrapper,
}

def _normalize_moe_intermediate(layer_output: object) -> np.ndarray:
    if isinstance(layer_output, dict):
        intermediate = layer_output["intermediate"]
        routing_weights = layer_output.get("routing_weights", None)
        if routing_weights is not None:
            normalized = (intermediate * routing_weights.unsqueeze(-1)).sum(dim=2)
        else:
            normalized = intermediate.mean(dim=2)
        return normalized.detach().cpu().numpy()
    return layer_output.detach().cpu().numpy()


def _plot_embedding(result, labels, method_name, save_path):
    fig, ax = plt.subplots(figsize=(6, 5))

    mask_b = labels == 1
    ax.scatter(
        result[mask_b, 0],
        result[mask_b, 1],
        c="blue",
        alpha=0.3,
        s=10,
        label=f"Other Tokens (n={mask_b.sum()})",
    )

    mask_a = labels == 0
    ax.scatter(
        result[mask_a, 0],
        result[mask_a, 1],
        c="red",
        alpha=0.8,
        s=30,
        label=f"First Token (n={mask_a.sum()})",
    )

    ax.set_xlabel(f"{method_name} Dim 1")
    ax.set_ylabel(f"{method_name} Dim 2")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.close()


def _plot_layer_head_attention_heatmap(
    attn_matrix: np.ndarray,
    count_matrix: np.ndarray,
    layer_idx: int,
    head_idx: int,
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

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    attn_masked = np.ma.masked_where(mask | (count_display == 0), attn_display)
    im = ax.imshow(attn_masked, aspect="auto", cmap="viridis", origin="upper")
    ax.set_xlabel("Key Position")
    ax.set_ylabel("Query Position")
    plt.colorbar(im, ax=ax, label="Attention Score")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    plt.close()


def fig6_1(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = "per_layer_per_head_attention_heatmaps",
    rm_bos: bool = False,
):
    if rm_bos and model_info["wrapper"] != "llama":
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

    print("[Fig6_1 - Per Layer/Head Attention Heatmaps] Model:", model_name)
    print(f"Num layers: {num_layers}, Num heads: {num_heads}")
    print(f"Target layers: 0 to {int(exp2_layer_idx)} (exp2_layer_idx={exp2_layer_idx})")
    print(f"Max seq len: {max_seq_len}")

    aggregator = LayerHeadAttentionScoreAggregator(
        max_seq_len, min(exp2_layer_idx + 2, num_layers), num_heads
    )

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
        for head_idx in range(num_heads):
            attn_matrix = mean_attn_all[layer_idx, head_idx, :, :]
            save_path = os.path.join(
                output_dir,
                model_name,
                f"layer{layer_idx}_head{head_idx}_attention.pdf",
            )
            _plot_layer_head_attention_heatmap(
                attn_matrix,
                count,
                layer_idx,
                head_idx,
                save_path=save_path,
            )

    print(f"All heatmaps saved to: {os.path.join(output_dir, model_name)}")
    return aggregator


def fig6_2(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = "first_mlp_head_ablation_visualization",
    rm_bos: bool = False,
):
    if rm_bos and model_info["wrapper"] == "qwen":
        print("QwenWrapper: qwen has no bos token, disable_bos is ignored")
        rm_bos = False

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    num_heads = wrapper_obj.model.config.num_attention_heads

    print("[Fig6_2 - First MLP Intermediate Head Ablation] Model:", model_name)
    print(f"Num heads: {num_heads}")
    print(f"Max seq len: {max_seq_len}")

    for head_idx in range(num_heads):
        set_a = []
        set_b = []

        for batch_idx, batch in tqdm(
            zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
            total=batch_cnt,
            desc=f"Head {head_idx}",
        ):
            for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
                intermediate = wrapper_obj.get_first_mlp_intermediate_states(
                    text,
                    disable_head_idx=head_idx,
                    disable_bos=rm_bos,
                )
                intermediate_np = _normalize_moe_intermediate(intermediate)
                intermediate_np = intermediate_np.squeeze(0)
                seq_len = intermediate_np.shape[0]

                set_a.append(intermediate_np[0, :])
                if seq_len > 1:
                    set_b.append(intermediate_np[1:, :])

                del intermediate
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if not set_a or not set_b:
            continue

        set_a = np.stack(set_a, axis=0)
        set_b = np.concatenate(set_b, axis=0)

        combined = np.vstack([set_a, set_b])
        if combined.shape[0] < 2:
            continue
        labels = np.array([0] * len(set_a) + [1] * len(set_b))

        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(combined)

        tsne = TSNE(
            n_components=2,
            random_state=42,
            perplexity=min(30, len(combined) - 1),
        )
        tsne_result = tsne.fit_transform(combined)

        pca_path = os.path.join(
            output_dir,
            model_name,
            "pca",
            f"head{head_idx}_visualization.pdf",
        )
        _plot_embedding(pca_result, labels, "PCA", pca_path)

        tsne_path = os.path.join(
            output_dir,
            model_name,
            "tsne",
            f"head{head_idx}_visualization.pdf",
        )
        _plot_embedding(tsne_result, labels, "t-SNE", tsne_path)
