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


def fig5_1(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 2048,
    output_dir: str = None,
    rm_bos: bool = True,
    apply_norm: bool = True,
):
    if output_dir is None:
        output_dir = "hidden_states_visualization"
        if not apply_norm:
            output_dir = f"{output_dir}_no_norm"
        if rm_bos:
            output_dir = f"{output_dir}_no_bos"

    if rm_bos and model_info["wrapper"] != "llama":
        print(f"{model_info['wrapper']}Wrapper: {model_info['wrapper']} has no bos token, disable_bos is ignored")
        rm_bos = False

    model_info_copy = model_info.copy()
    model_name = model_info_copy.pop("model_name")
    wrapper_type = model_info_copy.pop("wrapper")
    model_info_copy["max_seq_len"] = max_seq_len
    wrapper_obj = wrapper_map[wrapper_type](**model_info_copy)

    num_layers = wrapper_obj.model.config.num_hidden_layers

    all_layer_indices = []
    for i in range(num_layers + 1):
        all_layer_indices.append(i)
        if i < num_layers:
            all_layer_indices.append(i + 0.5)
    all_layer_indices.sort()

    print(f"[Fig5_1 - Hidden States Visualization] Model: {model_name}")
    print(f"Num layers: {num_layers}")
    print(f"Max seq len: {max_seq_len}")

    layer_sets = {layer_idx: {"A": [], "B": []} for layer_idx in all_layer_indices}

    total_samples = 0
    for batch_idx, batch in tqdm(
        zip(range(batch_cnt), read_in_batches(data_path, batch_size, field)),
        total=batch_cnt,
        desc="Processing batches",
    ):
        for text in tqdm(batch, desc=f"Batch {batch_idx}", leave=False):
            hidden_states = wrapper_obj.get_layer_activations(text, disable_bos=rm_bos)
            pre_mlp_hidden_states = wrapper_obj.get_pre_mlp_hidden_states(
                text,
                apply_norm=apply_norm,
                disable_bos=rm_bos,
            )

            for layer_idx in all_layer_indices:
                if layer_idx == int(layer_idx):
                    int_idx = int(layer_idx)
                    if int_idx >= len(hidden_states):
                        continue
                    target_hidden = hidden_states[int_idx]
                else:
                    int_idx = int(layer_idx)
                    if int_idx >= len(pre_mlp_hidden_states):
                        continue
                    target_hidden = pre_mlp_hidden_states[int_idx]

                target_hidden = target_hidden.squeeze(0).float()
                seq_len = target_hidden.shape[0]
                layer_sets[layer_idx]["A"].append(target_hidden[0, :].cpu().detach().numpy())
                for pos in range(1, seq_len):
                    layer_sets[layer_idx]["B"].append(target_hidden[pos, :].cpu().detach().numpy())

            total_samples += 1

            del hidden_states, pre_mlp_hidden_states
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print(f"Total samples processed: {total_samples}")

    for layer_idx in all_layer_indices:
        set_a = np.array(layer_sets[layer_idx]["A"])
        set_b = np.array(layer_sets[layer_idx]["B"])
        if set_a.size == 0 or set_b.size == 0:
            continue

        combined = np.vstack([set_a, set_b])
        labels = np.array([0] * len(set_a) + [1] * len(set_b))

        if len(combined) < 2:
            continue

        pca = PCA(n_components=2)
        pca_result = pca.fit_transform(combined)

        # tsne = TSNE(
        #     n_components=2,
        #     random_state=42,
        #     perplexity=min(30, len(combined) - 1),
        # )
        # tsne_result = tsne.fit_transform(combined)

        layer_name = f"layer{layer_idx}"
        pca_path = os.path.join(
            output_dir,
            model_name,
            "pca",
            f"{layer_name}_visualization.pdf",
        )
        _plot_embedding(pca_result, labels, "PCA", pca_path)

        # tsne_path = os.path.join(
        #     output_dir,
        #     model_name,
        #     "tsne",
        #     f"{layer_name}_visualization.pdf",
        # )
        # _plot_embedding(tsne_result, labels, "t-SNE", tsne_path)

    return layer_sets
