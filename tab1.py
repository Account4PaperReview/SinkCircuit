from data import read_in_batches
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import numpy as np


def compute_loss_with_repeat(model, tokenizer, texts, max_seq_len=64, n_repeat=1, add_bos=True):
    """
    Compute cross-entropy loss on the original sequence after repeating the first token n_repeat times.
    
    Args:
        model: language model
        tokenizer: tokenizer
        texts: list of texts
        max_seq_len: max sequence length (original sequence only, excluding repeats)
        n_repeat: number of times to repeat the first token (1 keeps the original sequence)
        add_bos: whether to keep the BOS token
            - True: first token is BOS, repeat BOS
            - False: remove BOS, first token is the first real token
    
    Returns:
        total_loss: total loss over the original sequence portion
        token_count: number of valid tokens (original sequence portion)
    """
    # Tokenize
    inputs = tokenizer(
        texts, 
        return_tensors="pt", 
        max_length=max_seq_len, 
        truncation=True,
        padding=True,
    ).to(model.device)
    
    input_ids = inputs["input_ids"]  # [batch, seq_len]
    attention_mask = inputs["attention_mask"]  # [batch, seq_len]
    
    # If BOS is removed, drop the first token.
    if not add_bos:
        input_ids = input_ids[:, 1:]
        attention_mask = attention_mask[:, 1:]
    
    batch_size, orig_seq_len = input_ids.shape
    
    # Repeat the first token.
    first_token = input_ids[:, 0:1]  # [batch, 1]
    first_mask = attention_mask[:, 0:1]  # [batch, 1]
    
    if n_repeat > 1:
        # Repeat the first token: [first, first, ..., rest_of_sequence]
        repeated_first = first_token.repeat(1, n_repeat)  # [batch, n_repeat]
        repeated_mask = first_mask.repeat(1, n_repeat)  # [batch, n_repeat]
        
        # Concatenate: [repeated_first, original_sequence[1:]]
        new_input_ids = torch.cat([repeated_first, input_ids[:, 1:]], dim=1)
        new_attention_mask = torch.cat([repeated_mask, attention_mask[:, 1:]], dim=1)
    else:
        # n_repeat = 1 keeps the original sequence.
        new_input_ids = input_ids
        new_attention_mask = attention_mask
    
    new_seq_len = new_input_ids.shape[1]
    
    # Forward pass.
    with torch.no_grad():
        outputs = model(input_ids=new_input_ids, attention_mask=new_attention_mask)
        logits = outputs.logits  # [batch, new_seq_len, vocab_size]
    
    # Compute loss.
    # Targets: new_input_ids[:, 1:]
    # Predictions: logits[:, :-1]
    shift_logits = logits[:, :-1, :].contiguous()  # [batch, new_seq_len-1, vocab_size]
    shift_labels = new_input_ids[:, 1:].contiguous()  # [batch, new_seq_len-1]
    shift_mask = new_attention_mask[:, 1:].contiguous()  # [batch, new_seq_len-1]
    
    # Per-position loss.
    loss_per_pos = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction='none'
    ).view(batch_size, -1)  # [batch, new_seq_len-1]
    
    # Build mask to keep only original-sequence loss (exclude repeats and BOS positions).
    # Repeat region: 0 to n_repeat-2 (predicting first_token[1:n_repeat]).
    # Original region: n_repeat-1 to end (predicting original_sequence[1:]).
    #
    # Also exclude positions where the target is BOS.
    bos_token_id = tokenizer.bos_token_id
    
    # Mask for original sequence positions only.
    orig_seq_mask = torch.zeros_like(loss_per_pos)
    # Original predictions start at position n_repeat-1 (predicting original_sequence[1]).
    if add_bos:
        # With BOS, original predictions start at n_repeat-1.
        # shift_labels[n_repeat-1] = new_input_ids[n_repeat] = input_ids[1] = t1
        orig_start = n_repeat - 1
    else:
        # Without BOS, still start at n_repeat-1.
        orig_start = n_repeat - 1
    
    if orig_start < loss_per_pos.shape[1]:
        orig_seq_mask[:, orig_start:] = 1.0
    
    # Exclude BOS targets.
    if add_bos and bos_token_id is not None:
        # Exclude BOS positions in shift_labels.
        bos_mask = (shift_labels != bos_token_id).float()
        orig_seq_mask = orig_seq_mask * bos_mask
    
    # Combine attention mask and original-sequence mask.
    final_mask = orig_seq_mask * shift_mask.float()
    
    # Masked loss.
    masked_loss = loss_per_pos * final_mask
    total_loss = masked_loss.sum().item()
    token_count = final_mask.sum().item()
    
    return total_loss, token_count


def run_experiment(
    model_info: dict,
    n_rep: int = 5,
    data_path: str = None,
    batch_size: int = 64,
    num_batches: int = 16,
    max_seq_len: int = 64,
    field: str = 'text',
):
    if data_path is None:
        data_path = os.environ.get("default_data", None)
    """
    Compare loss changes as the first token is repeated from 1 to n_rep times.
    For models with BOS, compare both keeping BOS and removing BOS.
    
    Args:
        model_info: model info dict
        n_rep: maximum repeat count
        data_path: dataset path
        batch_size: batch size
        num_batches: number of batches
        max_seq_len: max sequence length
        field: dataset field name
    """
    model_name = model_info["model_name"]
    model_path = model_info["model_path"]
    device = model_info.get("device", "auto")
    dtype = model_info.get("dtype", torch.float16)
    
    print(f"\n{'='*80}")
    print(f"Model: {model_name}")
    print(f"Path: {model_path}")
    print(f"n_rep: {n_rep}")
    print(f"{'='*80}")
    
    # Load model and tokenizer.
    model = AutoModelForCausalLM.from_pretrained(
        model_path, 
        torch_dtype=dtype, 
        device_map=device,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.eval()
    
    # Check BOS availability.
    has_bos = tokenizer.bos_token_id is not None
    print(f"Tokenizer bos_token: {tokenizer.bos_token}")
    print(f"Tokenizer bos_token_id: {tokenizer.bos_token_id}")
    print(f"Tokenizer add_bos_token: {getattr(tokenizer, 'add_bos_token', 'N/A')}")
    
    # Simple check of BOS behavior.
    test_text = "Hello"
    test_ids = tokenizer(test_text, return_tensors="pt")["input_ids"][0].tolist()
    print(f"Test tokenization of 'Hello': {test_ids}")
    print(f"Decoded: {[tokenizer.decode([tid]) for tid in test_ids]}")
    
    # Initialize results.
    # results[mode][r] = {'total_loss': ..., 'total_tokens': ...}
    # mode: 'with_bos' or 'without_bos'
    results = {
        'with_bos': {r: {'total_loss': 0.0, 'total_tokens': 0} for r in range(1, n_rep + 1)},
        'without_bos': {r: {'total_loss': 0.0, 'total_tokens': 0} for r in range(1, n_rep + 1)},
    }
    
    # Iterate over data.
    print(f"\nProcessing {num_batches} batches, batch_size={batch_size}, max_seq_len={max_seq_len}...")
    for batch_idx, texts in enumerate(tqdm(
        read_in_batches(data_path, batch_size, field=field),
        total=num_batches,
        desc="Processing batches"
    )):
        if batch_idx >= num_batches:
            break
        
        # Compute for each repeat count.
        for r in range(1, n_rep + 1):
            # Mode 1: keep BOS and repeat BOS.
            loss, tokens = compute_loss_with_repeat(
                model, tokenizer, texts, max_seq_len=max_seq_len, n_repeat=r, add_bos=True
            )
            results['with_bos'][r]['total_loss'] += loss
            results['with_bos'][r]['total_tokens'] += tokens
            
            # Mode 2: remove BOS and repeat first real token.
            if has_bos:
                loss, tokens = compute_loss_with_repeat(
                    model, tokenizer, texts, max_seq_len=max_seq_len, n_repeat=r, add_bos=False
                )
                results['without_bos'][r]['total_loss'] += loss
                results['without_bos'][r]['total_tokens'] += tokens
    
    # Average loss.
    avg_results = {
        'with_bos': {},
        'without_bos': {},
    }
    for mode in ['with_bos', 'without_bos']:
        for r in range(1, n_rep + 1):
            total_loss = results[mode][r]['total_loss']
            total_tokens = results[mode][r]['total_tokens']
            avg_results[mode][r] = total_loss / total_tokens if total_tokens > 0 else 0
    
    # Print results.
    print(f"\n{'='*80}")
    print(f"Results for {model_name}:")
    print(f"{'='*80}")
    
    # Mode 1: keep BOS.
   
    if has_bos:
        print(f"\n[Mode 1] With BOS (repeating BOS token):")
        print(f"{'Repeat':<10} {'Avg Loss':<15} {'Diff from r=1':<15} {'Rel %':<10}")
        print("-" * 50)
        base_loss_with_bos = avg_results['with_bos'][1]
        for r in range(1, n_rep + 1):
            loss = avg_results['with_bos'][r]
            diff = loss - base_loss_with_bos
            rel_diff = (diff / base_loss_with_bos * 100) if base_loss_with_bos > 0 else 0
            print(f"{r:<10} {loss:<15.6f} {diff:<+15.6f} {rel_diff:<+10.4f}")
    else:
        print(f"\n[Mode 1] Without BOS (repeating first real token):")
        print(f"{'Repeat':<10} {'Avg Loss':<15} {'Diff from r=1':<15} {'Rel %':<10}")
        print("-" * 50)
        base_loss_with_bos = avg_results['with_bos'][1]
        for r in range(1, n_rep + 1):
            loss = avg_results['with_bos'][r]
            diff = loss - base_loss_with_bos
            rel_diff = (diff / base_loss_with_bos * 100) if base_loss_with_bos > 0 else 0
            print(f"{r:<10} {loss:<15.6f} {diff:<+15.6f} {rel_diff:<+10.4f}")
    
    # Mode 2: remove BOS (only when BOS exists).
    if has_bos:
        print(f"\n[Mode 2] Without BOS (repeating first real token):")
        print(f"{'Repeat':<10} {'Avg Loss':<15} {'Diff from r=1':<15} {'Rel %':<10}")
        print("-" * 50)
        base_loss_without_bos = avg_results['without_bos'][1]
        for r in range(1, n_rep + 1):
            loss = avg_results['without_bos'][r]
            diff = loss - base_loss_without_bos
            rel_diff = (diff / base_loss_without_bos * 100) if base_loss_without_bos > 0 else 0
            print(f"{r:<10} {loss:<15.6f} {diff:<+15.6f} {rel_diff:<+10.4f}")
    
    return {
        'model_name': model_name,
        'n_rep': n_rep,
        'has_bos': has_bos,
        'avg_results': avg_results,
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
        },
        {
            "model_name": "Llama-3.2-3B-Instruct",
            "model_path": "meta-llama/Llama-3.2-3B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
        },
        {
            "model_name": "Llama-3.1-8B-Instruct",
            "model_path": "meta-llama/Llama-3.1-8B-Instruct",
            "device": "auto",
            "dtype": torch.float16,
        },
        {
            "model_name": "Mistral-7B-Instruct",
            "model_path": "mistralai/Mistral-7B-Instruct-v0.3",
            "device": "auto",
            "dtype": torch.float16,
        },
    ]
    
    n_rep = 10  # Max repeat count.
    
    all_results = []
    for model_info in model_infos:
        result = run_experiment(
            model_info=model_info,
            n_rep=n_rep,
            batch_size=64,
            num_batches=16,
            max_seq_len=64,
        )
        all_results.append(result)
    
    # Print summary results.
    print("\n" + "=" * 100)
    print("SUMMARY - Loss vs Repeat Count")
    print("=" * 100)
    
    for result in all_results:
        model_name = result['model_name']
        n_rep = result['n_rep']
        has_bos = result['has_bos']
        avg_results = result['avg_results']
        
        print(f"\n{model_name}:")
        
        # With BOS
        header = "  [Default]    " + " | ".join([f"r={r:<5}" for r in range(1, n_rep + 1)])
        print(header)
        losses = [f"{avg_results['with_bos'][r]:.4f}" for r in range(1, n_rep + 1)]
        print("  Loss:         " + " | ".join([f"{l:<6}" for l in losses]))
        
        if has_bos:
            # Without BOS
            header = "  [Without BOS] " + " | ".join([f"r={r:<5}" for r in range(1, n_rep + 1)])
            print(header)
            losses = [f"{avg_results['without_bos'][r]:.4f}" for r in range(1, n_rep + 1)]
            print("  Loss:         " + " | ".join([f"{l:<6}" for l in losses]))
