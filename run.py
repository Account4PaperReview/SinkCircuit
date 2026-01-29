import argparse
import os
import torch
import load_privacy  # noqa: F401  # load environment variables

from fig1 import fig1_1, fig1_2
from fig4 import fig4_1
from fig5 import fig5_1
from fig6 import fig6_1, fig6_2
from fig7 import fig7_1


def run_figure2(data_path: str, batch_size: int = 64, batch_cnt: int = 16, max_seq_len: int = 64):
    """
    Figure 2: Qwen3-4B(-Instruct) attention heatmaps + hidden state L2 norms.
    """
    print("Generating Figure 2...")

    model_infos = [
        {
            "model_name": "Qwen3-4B(-Instruct)",
            "model_path": "Qwen/Qwen3-4B",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "qwen",
            "exp2_layer_idx": 6.5,
            "circle_layers": [2 * 2, 2 * 7],  # odd number are half-integer layers
        },
    ]

    for model_info in model_infos:
        fig1_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=False,
        )

        fig1_2(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=False,
        )


def run_figure3(data_path: str, batch_size: int = 64, batch_cnt: int = 16, max_seq_len: int = 64):
    """
    Figure 3: Llama-3.1-8B-Instruct with/without BOS.
    """
    print("Generating Figure 3...")

    model_infos = [
        {
            "model_name": "Llama-3.1-8B-Instruct",
            "model_path": "meta-llama/Llama-3.1-8B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
            "exp2_layer_idx": 1.5,
            "circle_layers": [2 * 1, 2 * 2],  # odd number are half-integer layers
        },
    ]

    for model_info in model_infos:
        fig1_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=False,
        )

        fig1_2(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=False,
        )

        fig1_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )

        fig1_2(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )


def run_figure4(data_path: str, batch_size: int = 64, batch_cnt: int = 16, max_seq_len: int = 64):
    """
    Figure 4: Position-0 cosine similarity layer-wise.
    """
    print("Generating Figure 4...")

    model_infos = [
        {
            "model_name": "Llama-3.1-8B-Instruct",
            "model_path": "meta-llama/Llama-3.1-8B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
            "exp2_layer_idx": 1.5,
        },
    ]

    for model_info in model_infos:
        fig7_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )


def run_figure5(data_path: str, batch_size: int = 64, batch_cnt: int = 16, max_seq_len: int = 64):
    """
    Figure 5: MLP intermediate visualization + attention heatmaps.
    """
    print("Generating Figure 5...")

    model_infos = [
        {
            "model_name": "Llama-3.1-8B-Instruct",
            "model_path": "meta-llama/Llama-3.1-8B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
            "exp2_layer_idx": 1.5,
        },
    ]

    for model_info in model_infos:
        fig4_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )
        fig6_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )
        fig6_2(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )


def run_figure6(data_path: str, batch_size: int = 64, batch_cnt: int = 16, max_seq_len: int = 64):
    """
    Figure 6: Hidden states visualization (PCA).
    """
    print("Generating Figure 6...")

    model_infos = [
        {
            "model_name": "Llama-3.1-8B-Instruct",
            "model_path": "meta-llama/Llama-3.1-8B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
            "wrapper": "llama",
            "exp2_layer_idx": 1.5,
        },
    ]

    for model_info in model_infos:
        fig5_1(
            model_info,
            data_path=data_path,
            batch_size=batch_size,
            batch_cnt=batch_cnt,
            max_seq_len=max_seq_len,
            rm_bos=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Figures 2-6")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--batch_cnt", type=int, default=16, help="Number of batches")
    parser.add_argument(
        "--fig",
        type=str,
        default="all",
        choices=["2", "3", "4", "5", "6", "all"],
        help="Which figure to generate",
    )

    args = parser.parse_args()

    import load_privacy

    data_path = os.environ.get("default_data", None)
    if data_path is None:
        raise ValueError("default_data is not set, please set it in privacy.json, make sure to run download_fineweb_edu_10b.sh first")

    if args.fig in ["2", "all"]:
        run_figure2(data_path, args.batch_size, args.batch_cnt)

    if args.fig in ["3", "all"]:
        run_figure3(data_path, args.batch_size, args.batch_cnt)

    if args.fig in ["4", "all"]:
        run_figure4(data_path, args.batch_size, args.batch_cnt)

    if args.fig in ["5", "all"]:
        run_figure5(data_path, args.batch_size, args.batch_cnt)

    if args.fig in ["6", "all"]:
        run_figure6(data_path, args.batch_size, args.batch_cnt)
