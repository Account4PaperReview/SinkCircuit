import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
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

def _normalize_moe_intermediate(layer_output: object) -> torch.Tensor:
    if isinstance(layer_output, dict):
        intermediate = layer_output["intermediate"]
        routing_weights = layer_output.get("routing_weights", None)
        if routing_weights is not None:
            return (intermediate * routing_weights.unsqueeze(-1)).sum(dim=2)
        return intermediate.mean(dim=2)
    return layer_output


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


def fig4_1(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = None,
    rm_bos: bool = False,
):
    if output_dir is None:
        output_dir = "mlp_intermediate_visualization"
        if rm_bos:
            output_dir = f"{output_dir}_no_bos"

    if rm_bos and model_info["wrapper"] != "llama":
        print(f"{model_info['wrapper']}Wrapper: {model_info['wrapper']} has no bos token, disable_bos is ignored")
        rm_bos = False

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    exp2_layer_idx = model_info_copy.pop("exp2_layer_idx", 1.5)
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    max_layer_idx = int(exp2_layer_idx)
    all_layer_indices = list(range(max_layer_idx + 1))

    print(f"[Fig4_1 - MLP Intermediate Visualization] Model: {model_name}")
    print(f"Target layer indices: {all_layer_indices}")
    print(f"Max seq len: {max_seq_len}")

    layer_sets = {layer_idx: {"A": [], "B": []} for layer_idx in all_layer_indices}

    total_samples = 0
    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Processing batches",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            mlp_intermediate_states = wrapper_obj.get_mlp_intermediate_states(
                text,
                disable_bos=rm_bos,
            )

            for layer_idx in all_layer_indices:
                if layer_idx >= len(mlp_intermediate_states):
                    continue
                target_hidden = _normalize_moe_intermediate(mlp_intermediate_states[layer_idx])
                target_hidden = target_hidden.squeeze(0).float()
                seq_len = target_hidden.shape[0]

                layer_sets[layer_idx]["A"].append(target_hidden[0, :].cpu().numpy())
                for pos in range(1, seq_len):
                    layer_sets[layer_idx]["B"].append(target_hidden[pos, :].cpu().numpy())

            total_samples += 1

            del mlp_intermediate_states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Total samples processed: {total_samples}")

    for layer_idx in all_layer_indices:
        set_a = np.array(layer_sets[layer_idx]["A"])
        set_b = np.array(layer_sets[layer_idx]["B"])

        combined = np.vstack([set_a, set_b])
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
            f"layer{layer_idx}_visualization.pdf",
        )
        _plot_embedding(pca_result, labels, "PCA", pca_path)

        tsne_path = os.path.join(
            output_dir,
            model_name,
            "tsne",
            f"layer{layer_idx}_visualization.pdf",
        )
        _plot_embedding(tsne_result, labels, "t-SNE", tsne_path)

    return layer_sets
