import os

import numpy as np
import torch
from tqdm import tqdm

from data import read_in_batches
from fig1 import LayerHeadAttentionScoreAggregator, plot_layer_attention_heatmap
from model import LlamaWrapper, QwenWrapper, NeoxWrapper, OptWrapper, Olmo3Wrapper

wrapper_map = {
    "llama": LlamaWrapper,
    "qwen": QwenWrapper,
    "pythia": NeoxWrapper,
    "opt": OptWrapper,
    "olmo3": Olmo3Wrapper,
}


def fig3_1(
    model_info: dict,
    data_path: str,
    batch_size: int = 64,
    batch_cnt: int = 1,
    field: str = "text",
    max_seq_len: int = 64,
    output_dir: str = "max_aggr_attention_heatmaps_per_layer",
    rm_bos: bool = False,
):
    """
    Plot per-layer attention heatmaps after max aggregation across heads.
    Each head is first averaged across samples, then head-wise max is taken.
    """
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

    print("[Fig3_1 - Per Layer Attention Heatmaps (Head Max)] Model:", model_name)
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
        attn_matrix = np.max(mean_attn_all[layer_idx, :, :, :], axis=0)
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
