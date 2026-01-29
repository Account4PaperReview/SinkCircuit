import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask
import math

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos and
            sin so that they can be properly broadcasted to the dimensions of q and k.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


class LMWrapper:
    def __init__(self, 
        model_path: str,
        device: str = "auto",
        dtype: torch.dtype = torch.float16,
        max_seq_len: int = 2048,
        use_flash_attention_2: bool = True,
        backup_model_path: str = None,
        **kwargs,
    ):
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map=device, trust_remote_code=True, attn_implementation="flash_attention_2" if use_flash_attention_2 else "eager")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        except Exception as e:
            if backup_model_path is None:
                raise e
            self.tokenizer = AutoTokenizer.from_pretrained(backup_model_path, trust_remote_code=True)
            print(f"Warning: Failed to load tokenizer from {model_path}, using backup model from {backup_model_path}")
        self.max_seq_len = max_seq_len
        self.model.eval()

    def get_layer_activations(self, text: str, disable_bos=None):
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        outputs = self.model(**inputs, output_hidden_states=True)         
        return outputs.hidden_states

    def get_layer_attn_scores(
        self, 
        layer_qkv: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        mode: str = "attn", # "attn" or "direction" or "abs_attn",
        apply_softmax: bool = True,
    ):
        """
        Compute attention scores for each layer.
        
        Args:
            layer_qkv: List of (query, key, value) tuples for each layer
                - query: (batch, num_heads, seq_len, head_dim)
                - key: (batch, num_kv_heads, seq_len, head_dim)  
                - value: (batch, num_kv_heads, seq_len, head_dim)
        
        Returns:
            layer_attn_scores: List of attention scores for each layer
                - Each element has shape (batch, num_heads, seq_len, seq_len)
        """
        layer_attn_scores = []
        
        for q, k, v in layer_qkv:
            # query: (batch, num_heads, seq_len, head_dim)
            # key: (batch, num_kv_heads, seq_len, head_dim)

            query_states = q.to('cuda' if torch.cuda.is_available() else 'cpu')
            key_states = k.to('cuda' if torch.cuda.is_available() else 'cpu')
            value_states = v.to('cuda' if torch.cuda.is_available() else 'cpu')

            num_heads = query_states.shape[1]
            num_kv_heads = key_states.shape[1]
            head_dim = query_states.shape[-1]
            seq_len = query_states.shape[-2]
            
            # GQA: Repeat key and value to match the number of query heads
            n_rep = num_heads // num_kv_heads
            key_states = repeat_kv(key_states, n_rep)
            
            # Compute Q @ K^T / sqrt(head_dim)
            # (batch, num_heads, seq_len, head_dim) @ (batch, num_heads, head_dim, seq_len)
            # -> (batch, num_heads, seq_len, seq_len)
            if mode == "attn":
                attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_dim ** 0.5)
            elif mode == "direction":
                query_states = query_states / torch.norm(query_states, dim=-1, keepdim=True)
                key_states = key_states / torch.norm(key_states, dim=-1, keepdim=True)
                attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1))
            elif mode == "intensity":
                query_states = torch.norm(query_states, dim=-1, keepdim=True)
                key_states = torch.norm(key_states, dim=-1, keepdim=True)
                attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1))
            else:
                raise ValueError(f"Invalid mode: {mode}")
            
            # Apply causal mask (lower triangular matrix)
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=attn_weights.device), diagonal=1)
            attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))
            
            # Apply softmax
            if apply_softmax:
                attn_scores = torch.softmax(attn_weights, dim=-1)
            else:
                attn_scores = attn_weights
            
            layer_attn_scores.append(attn_scores.detach().cpu())
        
        return layer_attn_scores

    def get_pre_normed_hidden_states(self, hidden_states: list[torch.Tensor]):
        pre_normed_hidden_states = []
        for i, hidden_state in enumerate(hidden_states[:-1]):
            pre_normed_hidden_state = self.model.model.layers[i].input_layernorm(hidden_state.to(self.model.device))
            pre_normed_hidden_states.append(pre_normed_hidden_state.detach().cpu())
        return pre_normed_hidden_states


class LlamaWrapper(LMWrapper):
    def __init__(self, model_path: str, device: str = "auto", dtype: torch.dtype = torch.float16, max_seq_len: int = 2048, use_flash_attention_2: bool = True, **kwargs):
        super().__init__(model_path, device, dtype, max_seq_len, use_flash_attention_2, **kwargs)

    def get_layer_activations_apply_pos_bias(self, text: str, pos_bias: int = 0, disable_bos=None, replace_by=None):
        """
        Get hidden states for each layer with position bias applied.
        
        Simulates LlamaModel.forward logic, modifying position_ids before generating position_embeddings.
        
        Args:
            text: Input text
            pos_bias: Offset for position_ids, e.g., pos_bias=100 makes position_ids start from 100
            disable_bos: Whether to remove the bos token
            replace_by: Replace the first token's position_id with the specified value
        
        Returns:
            all_hidden_states: List of hidden states for each layer, including embedding layer and all decoder layer outputs
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]
        
        # ============ Simulate LlamaModel.forward ============
        # Step 1: Get inputs_embeds
        inputs_embeds = self.model.model.embed_tokens(input_ids)
        
        # Step 2: Generate cache_position
        cache_position = torch.arange(seq_len, device=self.model.device)
        
        # Step 3: Generate position_ids and apply modifications
        position_ids = cache_position.unsqueeze(0)
        
        # Step 4: Create causal_mask
        causal_mask = create_causal_mask(
            config=self.model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )

        cu_seq_lens_q = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        cu_seq_lens_k = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        max_length_q = seq_len
        max_length_k = seq_len

        # Override position_ids for RoPE
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias
        if replace_by is not None:
            position_ids = position_ids.clone()
            position_ids[..., 0] = replace_by
        
        # Step 5: Generate position_embeddings (before passing to decoder layers)
        hidden_states = inputs_embeds
        position_embeddings = self.model.model.rotary_emb(hidden_states, position_ids)
        
        # Step 6: Iterate through decoder layers
        all_hidden_states = [hidden_states.detach().cpu()]
        
        for decoder_layer in self.model.model.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
            )
            all_hidden_states.append(hidden_states.detach().cpu())
        
        # Step 7: Apply final norm
        hidden_states = self.model.model.norm(hidden_states)
        all_hidden_states[-1] = hidden_states.detach().cpu()
        
        return tuple(all_hidden_states)

    def get_layer_qkv(self, text, apply_rope=True, disable_bos=None, pos_bias=None):
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        if pos_bias is not None:
            position_ids = position_ids + pos_bias
        
        # Get rotary embeddings (cos, sin)
        rotary_emb = self.model.model.rotary_emb
        cos, sin = rotary_emb(all_hidden_states[0], position_ids)
        
        # Get head_dim, compatible with different model configurations
        head_dim = getattr(self.model.config, "head_dim", None)
        if head_dim is None:
            head_dim = self.model.config.hidden_size // self.model.config.num_attention_heads
        
        layer_qkv = []
        for i in range(len(all_hidden_states) - 1): # last layer is the output layer
            hidden_states = self.model.model.layers[i].input_layernorm(all_hidden_states[i])
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, head_dim)
            query_states = self.model.model.layers[i].self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.model.model.layers[i].self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.model.model.layers[i].self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            q_device = query_states.device
            k_device = key_states.device
            cos_device = cos.device
            sin_device = sin.device
            all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
            if not all_on_q_device:
                orig_k_device = key_states.device
                orig_cos_device = cos.device
                orig_sin_device = sin.device
                key_states = key_states.to(q_device)
                cos = cos.to(q_device)
                sin = sin.to(q_device)

            if apply_rope:
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if not all_on_q_device:
                key_states = key_states.to(orig_k_device)
                cos = cos.to(orig_cos_device)
                sin = sin.to(orig_sin_device)            
            
            layer_qkv.append((query_states.detach().cpu(), key_states.detach().cpu(), value_states.detach().cpu()))
        
        return layer_qkv

    def get_attn_output(self, text: str, disable_bos=None):
        """
        Compute the output of each layer's attention module (before residual connection).
        
        According to LlamaDecoderLayer.forward:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            attn_output, _ = self.self_attn(...)  # <-- returns this
            hidden_states = residual + attn_output
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
        
        Returns:
            (all_hidden_states, attn_outputs): 
                - all_hidden_states: Input hidden states for each layer (for residual connection)
                - attn_outputs: Direct output of self_attn for each layer (before residual connection)
        """
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids and position_embeddings
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        position_embeddings = self.model.model.rotary_emb(all_hidden_states[0], position_ids)
        
        attn_outputs = []
        for i in range(len(all_hidden_states) - 1):
            hidden_states = self.model.model.layers[i].input_layernorm(all_hidden_states[i].to(self.model.device))
            
            # Call self_attn module
            attn_output, _ = self.model.model.layers[i].self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
            )
            
            attn_outputs.append(attn_output.detach().cpu())
        
        return all_hidden_states, attn_outputs

    def get_pre_mlp_hidden_states(self, text: str, apply_norm: bool = True, disable_bos=None):
        """
        Compute hidden states after attention module and before MLP module.
        
        According to LlamaDecoderLayer.forward:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(...)
            hidden_states = residual + hidden_states  # <-- after attention
            
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)  # <-- before MLP (if apply_norm)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
        
        Args:
            text: Input text
            apply_norm: Whether to apply post_attention_layernorm
            disable_bos: Whether to remove the bos token
        
        Returns:
            pre_mlp_hidden_states: Hidden states after attention and before MLP for each layer
        """
        all_hidden_states, attn_outputs = self.get_attn_output(text, disable_bos=disable_bos)
        
        pre_mlp_hidden_states = []
        for i, attn_output in enumerate(attn_outputs):
            residual = all_hidden_states[i].to(self.model.device)
            hidden_states = residual + attn_output.to(self.model.device)
            
            # Apply post_attention_layernorm if needed
            if apply_norm:
                hidden_states = self.model.model.layers[i].post_attention_layernorm(hidden_states)
            
            pre_mlp_hidden_states.append(hidden_states.detach().cpu())
        
        return pre_mlp_hidden_states

    def get_mlp_intermediate_states(self, text: str, disable_bos=None):
        """
        Get per-layer MLP intermediate activations before down projection.
        """
        pre_mlp_hidden_states = self.get_pre_mlp_hidden_states(text, apply_norm=True, disable_bos=disable_bos)
        intermediate_states = []
        for i, hidden_states in enumerate(pre_mlp_hidden_states):
            hidden_states = hidden_states.to(self.model.device)
            mlp = self.model.model.layers[i].mlp
            intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
            intermediate_states.append(intermediate.detach().cpu())
        return intermediate_states

    def get_first_mlp_intermediate_states(self, text: str, disable_head_idx: int = None, disable_bos=None):
        """
        Get the first layer MLP intermediate activations before down projection.
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]

        hidden_states = self.model.model.embed_tokens(input_ids)
        layer = self.model.model.layers[0]
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)

        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        cos, sin = self.model.model.rotary_emb(hidden_states, position_ids)

        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)
        query_states = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        q_device = query_states.device
        k_device = key_states.device
        cos_device = cos.device
        sin_device = sin.device
        all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
        if not all_on_q_device:
            orig_k_device = key_states.device
            orig_cos_device = cos.device
            orig_sin_device = sin.device
            key_states = key_states.to(q_device)
            cos = cos.to(q_device)
            sin = sin.to(q_device)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if not all_on_q_device:
            key_states = key_states.to(orig_k_device)
            cos = cos.to(orig_cos_device)
            sin = sin.to(orig_sin_device)          

        num_heads = query_states.shape[1]
        num_kv_heads = key_states.shape[1]
        n_rep = num_heads // num_kv_heads
        key_states = repeat_kv(key_states, n_rep)
        value_states = repeat_kv(value_states, n_rep)
        if disable_head_idx is not None and 0 <= disable_head_idx < num_heads:
            value_states = value_states.clone()
            value_states[:, disable_head_idx, :, :] = 0

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_dim ** 0.5)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=attn_weights.device),
            diagonal=1,
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))
        if attention_mask is not None:
            attn_mask = attention_mask[:, None, None, :] == 0
            attn_weights = attn_weights.masked_fill(attn_mask, float("-inf"))

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(input_shape[0], seq_len, -1)
        attn_output = layer.self_attn.o_proj(attn_output)

        hidden_states = residual + attn_output
        hidden_states = layer.post_attention_layernorm(hidden_states)

        mlp = layer.mlp
        intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
        return intermediate.detach().cpu()


def apply_rotary_pos_emb_neox(q, k, cos, sin, unsqueeze_dim=1):
    """
    Applies Rotary Position Embedding to the query and key tensors for GPT-NeoX.
    GPT-NeoX only applies rotary to a portion of the head dimensions (rotary_ndims).
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


class NeoxWrapper(LMWrapper):
    def __init__(self, model_path: str, device: str = "auto", dtype: torch.dtype = torch.float16, max_seq_len: int = 2048, use_flash_attention_2: bool = True, **kwargs):
        super().__init__(model_path, device, dtype, max_seq_len, use_flash_attention_2, **kwargs)

    def get_layer_activations_apply_pos_bias(self, text: str, pos_bias: int = 0, disable_bos=None, replace_by=None):
        """
        Get hidden states for each layer with position bias applied.
        
        Simulates GPTNeoXModel.forward logic, modifying position_ids before generating position_embeddings.
        
        Args:
            text: Input text
            pos_bias: Offset for position_ids, e.g., pos_bias=100 makes position_ids start from 100
            disable_bos: Whether to remove the bos token
            replace_by: Replace the first token's position_id with the specified value
        
        Returns:
            all_hidden_states: List of hidden states for each layer, including embedding layer and all decoder layer outputs
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]
        
        # ============ Simulate GPTNeoXModel.forward ============
        # Step 1: Get inputs_embeds
        inputs_embeds = self.model.gpt_neox.embed_in(input_ids)
        
        # Step 2: Generate cache_position
        cache_position = torch.arange(seq_len, device=self.model.device)
        
        # Step 3: Generate position_ids and apply modifications
        position_ids = cache_position.unsqueeze(0)

        # Step 4: Create causal_mask
        causal_mask = create_causal_mask(
            config=self.model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )

        cu_seq_lens_q = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        cu_seq_lens_k = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        max_length_q = seq_len
        max_length_k = seq_len

        # Override position_ids for RoPE
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias
        if replace_by is not None:
            position_ids = position_ids.clone()
            position_ids[..., 0] = replace_by
        
        # Step 5: Apply embedding dropout
        hidden_states = self.model.gpt_neox.emb_dropout(inputs_embeds)
        
        # Step 6: Generate position_embeddings (before passing to decoder layers)
        position_embeddings = self.model.gpt_neox.rotary_emb(hidden_states, position_ids)
        
        # Step 7: Iterate through decoder layers
        all_hidden_states = [hidden_states.detach().cpu()]
        
        for layer in self.model.gpt_neox.layers:
            outputs = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                head_mask=None,
                layer_past=None,
                use_cache=False,
                output_attentions=False,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
            )
            hidden_states = outputs[0]
            all_hidden_states.append(hidden_states.detach().cpu())
        
        # Step 8: Apply final layer norm
        hidden_states = self.model.gpt_neox.final_layer_norm(hidden_states)
        all_hidden_states[-1] = hidden_states.detach().cpu()
        
        return tuple(all_hidden_states)

    def get_layer_qkv(self, text, apply_rope=True, disable_bos=None, pos_bias=None):
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        if pos_bias is not None:
            position_ids = position_ids + pos_bias
        
        # Get rotary embeddings (cos, sin)
        rotary_emb = self.model.gpt_neox.rotary_emb
        cos, sin = rotary_emb(all_hidden_states[0], position_ids)
        
        # GPT-NeoX configuration
        num_attention_heads = self.model.config.num_attention_heads
        head_size = self.model.config.hidden_size // num_attention_heads
        
        layer_qkv = []
        for i in range(len(all_hidden_states) - 1):  # last layer is the output layer
            hidden_states = self.model.gpt_neox.layers[i].input_layernorm(all_hidden_states[i])
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, 3 * head_size)
            
            # GPT-NeoX uses a combined query_key_value layer
            qkv = self.model.gpt_neox.layers[i].attention.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
            query_states, key_states, value_states = qkv.chunk(3, dim=-1)

            q_device = query_states.device
            k_device = key_states.device
            cos_device = cos.device
            sin_device = sin.device
            all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
            if not all_on_q_device:
                orig_k_device = key_states.device
                orig_cos_device = cos.device
                orig_sin_device = sin.device
                key_states = key_states.to(q_device)
                cos = cos.to(q_device)
                sin = sin.to(q_device)

            if apply_rope:
                query_states, key_states = apply_rotary_pos_emb_neox(query_states, key_states, cos, sin)

            if not all_on_q_device:
                key_states = key_states.to(orig_k_device)
                cos = cos.to(orig_cos_device)
                sin = sin.to(orig_sin_device)
            
            layer_qkv.append((query_states.detach().cpu(), key_states.detach().cpu(), value_states.detach().cpu()))
        
        return layer_qkv

    def get_pre_normed_hidden_states(self, hidden_states: list[torch.Tensor]):
        pre_normed_hidden_states = []
        for i, hidden_state in enumerate(hidden_states[:-1]):
            pre_normed_hidden_state = self.model.gpt_neox.layers[i].input_layernorm(hidden_state.to(self.model.device))
            pre_normed_hidden_states.append(pre_normed_hidden_state.detach().cpu())
        return pre_normed_hidden_states

    def get_attn_output(self, text: str, disable_bos=None):
        """
        Compute the output of each layer's attention module (before residual connection).
        
        GPT-NeoX has two modes (use_parallel_residual):
        - parallel: x = x + attn(ln1(x)) + mlp(ln2(x))
        - sequential: x = x + attn(ln1(x)); x = x + mlp(ln2(x))
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
        
        Returns:
            (all_hidden_states, attn_outputs): 
                - all_hidden_states: Input hidden states for each layer (for residual connection)
                - attn_outputs: Direct output of attention for each layer (before residual connection)
        """
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids and position_embeddings
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        position_embeddings = self.model.gpt_neox.rotary_emb(all_hidden_states[0], position_ids)
        
        attn_outputs = []
        for i in range(len(all_hidden_states) - 1):
            hidden_states = self.model.gpt_neox.layers[i].input_layernorm(all_hidden_states[i].to(self.model.device))
            
            # Call attention module
            attn_output, _ = self.model.gpt_neox.layers[i].attention(
                hidden_states=hidden_states,
                attention_mask=None,
                position_embeddings=position_embeddings,
            )
            
            attn_outputs.append(attn_output.detach().cpu())
        
        return all_hidden_states, attn_outputs

    def get_pre_mlp_hidden_states(self, text: str, apply_norm: bool = True, disable_bos=None):
        """
        Compute hidden states after attention module and before MLP module.
        
        GPT-NeoX has two modes (use_parallel_residual):
        - parallel: x = x + attn(ln1(x)) + mlp(ln2(x))
        - sequential: x = x + attn(ln1(x)); x = x + mlp(ln2(x))
        
        Args:
            text: Input text
            apply_norm: Whether to apply post_attention_layernorm
            disable_bos: Whether to remove the bos token
        
        Returns:
            pre_mlp_hidden_states: Hidden states after attention and before MLP for each layer
        """
        all_hidden_states, attn_outputs = self.get_attn_output(text, disable_bos=disable_bos)
        
        pre_mlp_hidden_states = []
        for i, attn_output in enumerate(attn_outputs):
            residual = all_hidden_states[i].to(self.model.device)
            hidden_states = residual + attn_output.to(self.model.device)
            
            # Apply post_attention_layernorm if needed
            if apply_norm:
                hidden_states = self.model.gpt_neox.layers[i].post_attention_layernorm(hidden_states)
            
            pre_mlp_hidden_states.append(hidden_states.detach().cpu())
        
        return pre_mlp_hidden_states

    def get_mlp_intermediate_states(self, text: str, disable_bos=None):
        """
        Get per-layer MLP intermediate activations before down projection.
        """
        pre_mlp_hidden_states = self.get_pre_mlp_hidden_states(text, apply_norm=True, disable_bos=disable_bos)
        intermediate_states = []
        for i, hidden_states in enumerate(pre_mlp_hidden_states):
            hidden_states = hidden_states.to(self.model.device)
            mlp = self.model.gpt_neox.layers[i].mlp
            intermediate = mlp.act(mlp.dense_h_to_4h(hidden_states))
            intermediate_states.append(intermediate.detach().cpu())
        return intermediate_states

    def get_first_mlp_intermediate_states(self, text: str, disable_head_idx: int = None, disable_bos=None):
        """
        Get the first layer MLP intermediate activations before down projection.
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]

        hidden_states = self.model.gpt_neox.embed_in(input_ids)
        hidden_states = self.model.gpt_neox.emb_dropout(hidden_states)

        layer = self.model.gpt_neox.layers[0]
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)

        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        cos, sin = self.model.gpt_neox.rotary_emb(hidden_states, position_ids)

        num_attention_heads = self.model.config.num_attention_heads
        head_size = self.model.config.hidden_size // num_attention_heads

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, 3 * head_size)
        qkv = layer.attention.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states, key_states, value_states = qkv.chunk(3, dim=-1)

        q_device = query_states.device
        k_device = key_states.device
        cos_device = cos.device
        sin_device = sin.device
        all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
        if not all_on_q_device:
            orig_k_device = key_states.device
            orig_cos_device = cos.device
            orig_sin_device = sin.device
            key_states = key_states.to(q_device)
            cos = cos.to(q_device)
            sin = sin.to(q_device)

        query_states, key_states = apply_rotary_pos_emb_neox(query_states, key_states, cos, sin)

        if not all_on_q_device:
            key_states = key_states.to(orig_k_device)
            cos = cos.to(orig_cos_device)
            sin = sin.to(orig_sin_device)

        if disable_head_idx is not None and 0 <= disable_head_idx < num_attention_heads:
            value_states = value_states.clone()
            value_states[:, disable_head_idx, :, :] = 0

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_size ** 0.5)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=attn_weights.device),
            diagonal=1,
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))
        if attention_mask is not None:
            attn_mask = attention_mask[:, None, None, :] == 0
            attn_weights = attn_weights.masked_fill(attn_mask, float("-inf"))

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(input_shape[0], seq_len, -1)
        attn_output = layer.attention.dense(attn_output)

        hidden_states = residual + attn_output
        hidden_states = layer.post_attention_layernorm(hidden_states)

        mlp = layer.mlp
        intermediate = mlp.act(mlp.dense_h_to_4h(hidden_states))
        return intermediate.detach().cpu()


class QwenWrapper(LMWrapper):
    def __init__(self, model_path: str, device: str = "auto", dtype: torch.dtype = torch.float16, max_seq_len: int = 2048, use_flash_attention_2: bool = True, backup_model_path: str = None, **kwargs):
        backup_model_path = None
        super().__init__(model_path, device, dtype, max_seq_len, use_flash_attention_2, backup_model_path, **kwargs)

    def get_layer_activations(self, text: str, disable_bos=None):
        if disable_bos:
            print("QwenWrapper: qwen has no bos token, disable_bos is ignored")
        return super().get_layer_activations(text)

    def get_layer_activations_apply_pos_bias(self, text: str, pos_bias: int = 0, disable_bos=None, replace_by=None):
        """
        Get hidden states for each layer with position bias applied.
        
        Simulates Qwen3Model.forward logic, modifying position_ids before generating position_embeddings.
        
        Note: Qwen has no bos token, disable_bos parameter will be ignored.
        
        Args:
            text: Input text
            pos_bias: Offset for position_ids, e.g., pos_bias=100 makes position_ids start from 100
            disable_bos: Whether to remove the bos token (Qwen has no bos token, this parameter is ignored)
            replace_by: Replace the first token's position_id with the specified value
        
        Returns:
            all_hidden_states: List of hidden states for each layer, including embedding layer and all decoder layer outputs
        """
        if disable_bos:
            print("QwenWrapper: qwen has no bos token, disable_bos is ignored")
        
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]
        
        # ============ Simulate Qwen3Model.forward ============
        # Step 1: Get inputs_embeds
        inputs_embeds = self.model.model.embed_tokens(input_ids)
        
        # Step 2: Generate cache_position
        cache_position = torch.arange(seq_len, device=self.model.device)
        
        # Step 3: Generate position_ids and apply modifications
        position_ids = cache_position.unsqueeze(0)
        
        # Step 4: Create causal_mask
        causal_mask = create_causal_mask(
            config=self.model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )

        cu_seq_lens_q = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        cu_seq_lens_k = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        max_length_q = seq_len
        max_length_k = seq_len

        # Override position_ids for RoPE
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias
        if replace_by is not None:
            position_ids = position_ids.clone()
            position_ids[..., 0] = replace_by        
        
        # Step 5: Generate position_embeddings (before passing to decoder layers)
        hidden_states = inputs_embeds
        position_embeddings = self.model.model.rotary_emb(hidden_states, position_ids)
        
        # Step 6: Iterate through decoder layers
        all_hidden_states = [hidden_states.detach().cpu()]
        
        for decoder_layer in self.model.model.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
            )
            all_hidden_states.append(hidden_states.detach().cpu())
        
        # Step 7: Apply final norm
        hidden_states = self.model.model.norm(hidden_states)
        all_hidden_states[-1] = hidden_states.detach().cpu()
        
        return tuple(all_hidden_states)

    def get_layer_qkv(self, text, apply_rope=True, disable_bos=None, pos_bias=None):
        if disable_bos:
            print("QwenWrapper: qwen has no bos token, disable_bos is ignored")
            disable_bos = None

        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        if pos_bias is not None:
            position_ids = position_ids + pos_bias
        
        # Get rotary embeddings (cos, sin)
        rotary_emb = self.model.model.rotary_emb
        cos, sin = rotary_emb(all_hidden_states[0], position_ids)
        
        # Compatible with Qwen3 MoE, use getattr to get head_dim
        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        
        layer_qkv = []
        for i in range(len(all_hidden_states) - 1):  # last layer is the output layer
            hidden_states = self.model.model.layers[i].input_layernorm(all_hidden_states[i])
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, head_dim)
            
            # Qwen3 specific: Apply RMSNorm (q_norm and k_norm) after Q and K projection
            if hasattr(self.model.model.layers[i].self_attn, "q_norm") and hasattr(self.model.model.layers[i].self_attn, "k_norm"):
                query_states = self.model.model.layers[i].self_attn.q_norm(
                    self.model.model.layers[i].self_attn.q_proj(hidden_states).view(hidden_shape)
                ).transpose(1, 2)
                key_states = self.model.model.layers[i].self_attn.k_norm(
                    self.model.model.layers[i].self_attn.k_proj(hidden_states).view(hidden_shape)
                ).transpose(1, 2)
            else:
                query_states = self.model.model.layers[i].self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                key_states = self.model.model.layers[i].self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            value_states = self.model.model.layers[i].self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            # If query_states, key_states, cos, sin are not all on query_states' device, move them all to q's device
            q_device = query_states.device
            k_device = key_states.device
            cos_device = cos.device
            sin_device = sin.device
            all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
            if not all_on_q_device:
                orig_k_device = key_states.device
                orig_cos_device = cos.device
                orig_sin_device = sin.device
                key_states = key_states.to(q_device)
                cos = cos.to(q_device)
                sin = sin.to(q_device)

            if apply_rope:
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if not all_on_q_device:
                key_states = key_states.to(orig_k_device)
                cos = cos.to(orig_cos_device)
                sin = sin.to(orig_sin_device)
            
            layer_qkv.append((query_states.detach().cpu(), key_states.detach().cpu(), value_states.detach().cpu()))
        
        return layer_qkv

    def get_attn_output(self, text: str, disable_bos=None):
        """
        Compute the output of each layer's attention module (before residual connection).
        
        According to Qwen3DecoderLayer.forward:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            attn_output, _ = self.self_attn(...)  # <-- returns this
            hidden_states = residual + attn_output
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
        
        Returns:
            (all_hidden_states, attn_outputs): 
                - all_hidden_states: Input hidden states for each layer (for residual connection)
                - attn_outputs: Direct output of self_attn for each layer (before residual connection)
        """
        if disable_bos:
            print("QwenWrapper: qwen has no bos token, disable_bos is ignored")
            disable_bos = None

        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids and position_embeddings
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        position_embeddings = self.model.model.rotary_emb(all_hidden_states[0], position_ids)
        
        attn_outputs = []
        for i in range(len(all_hidden_states) - 1):
            hidden_states = self.model.model.layers[i].input_layernorm(all_hidden_states[i].to(self.model.device))
            
            # Call self_attn module
            attn_output, _ = self.model.model.layers[i].self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
            )
            
            attn_outputs.append(attn_output.detach().cpu())
        
        return all_hidden_states, attn_outputs

    def get_pre_mlp_hidden_states(self, text: str, apply_norm: bool = True, disable_bos=None):
        """
        Compute hidden states after attention module and before MLP module.
        
        According to Qwen3DecoderLayer.forward:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(...)
            hidden_states = residual + hidden_states  # <-- after attention
            
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)  # <-- before MLP (if apply_norm)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
        
        Args:
            text: Input text
            apply_norm: Whether to apply post_attention_layernorm
            disable_bos: Whether to remove the bos token
        
        Returns:
            pre_mlp_hidden_states: Hidden states after attention and before MLP for each layer
        """
        all_hidden_states, attn_outputs = self.get_attn_output(text, disable_bos=disable_bos)
        
        pre_mlp_hidden_states = []
        for i, attn_output in enumerate(attn_outputs):
            residual = all_hidden_states[i].to(self.model.device)
            hidden_states = residual + attn_output.to(self.model.device)
            
            # Apply post_attention_layernorm if needed
            if apply_norm:
                hidden_states = self.model.model.layers[i].post_attention_layernorm(hidden_states)
            
            pre_mlp_hidden_states.append(hidden_states.detach().cpu())
        
        return pre_mlp_hidden_states

    def get_mlp_intermediate_states(self, text: str, disable_bos=None):
        """
        Get per-layer MLP intermediate activations before down projection.
        """
        pre_mlp_hidden_states = self.get_pre_mlp_hidden_states(text, apply_norm=True, disable_bos=disable_bos)
        intermediate_states = []
        for i, hidden_states in enumerate(pre_mlp_hidden_states):
            hidden_states = hidden_states.to(self.model.device)
            mlp = self.model.model.layers[i].mlp
            if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
                # MoE: return per-token, per-expert intermediates with routing metadata.
                hidden_states_flat = hidden_states.view(-1, hidden_states.shape[-1])
                router_logits = mlp.gate(hidden_states_flat)
                routing_weights = torch.softmax(router_logits, dim=1, dtype=torch.float)
                routing_weights, selected_experts = torch.topk(routing_weights, mlp.top_k, dim=-1)
                if mlp.norm_topk_prob:
                    routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
                routing_weights = routing_weights.to(hidden_states_flat.dtype)

                intermediate_size = mlp.experts[0].intermediate_size
                moe_intermediate = torch.zeros(
                    hidden_states_flat.shape[0],
                    mlp.top_k,
                    intermediate_size,
                    device=hidden_states_flat.device,
                    dtype=hidden_states_flat.dtype,
                )
                for expert_idx, expert_layer in enumerate(mlp.experts):
                    token_idx, expert_pos = torch.where(selected_experts == expert_idx)
                    if token_idx.numel() == 0:
                        continue
                    current_states = hidden_states_flat[token_idx]
                    expert_intermediate = expert_layer.act_fn(expert_layer.gate_proj(current_states)) * expert_layer.up_proj(current_states)
                    moe_intermediate[token_idx, expert_pos] = expert_intermediate

                batch_size, seq_len, _ = hidden_states.shape
                intermediate_states.append({
                    "intermediate": moe_intermediate.view(batch_size, seq_len, mlp.top_k, intermediate_size).detach().cpu(),
                    "routing_weights": routing_weights.view(batch_size, seq_len, mlp.top_k).detach().cpu(),
                    "selected_experts": selected_experts.view(batch_size, seq_len, mlp.top_k).detach().cpu(),
                })
            else:
                intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
                intermediate_states.append(intermediate.detach().cpu())
        return intermediate_states

    def get_first_mlp_intermediate_states(self, text: str, disable_head_idx: int = None, disable_bos=None):
        """
        Get the first layer MLP intermediate activations before down projection.
        """
        if disable_bos:
            print("QwenWrapper: qwen has no bos token, disable_bos is ignored")
            disable_bos = None

        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]

        hidden_states = self.model.model.embed_tokens(input_ids)
        layer = self.model.model.layers[0]
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)

        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        cos, sin = self.model.model.rotary_emb(hidden_states, position_ids)

        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)

        if hasattr(layer.self_attn, "q_norm") and hasattr(layer.self_attn, "k_norm"):
            query_states = layer.self_attn.q_norm(
                layer.self_attn.q_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
            key_states = layer.self_attn.k_norm(
                layer.self_attn.k_proj(hidden_states).view(hidden_shape)
            ).transpose(1, 2)
        else:
            query_states = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        q_device = query_states.device
        k_device = key_states.device
        cos_device = cos.device
        sin_device = sin.device
        all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
        if not all_on_q_device:
            orig_k_device = key_states.device
            orig_cos_device = cos.device
            orig_sin_device = sin.device
            key_states = key_states.to(q_device)
            cos = cos.to(q_device)
            sin = sin.to(q_device)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if not all_on_q_device:
            key_states = key_states.to(orig_k_device)
            cos = cos.to(orig_cos_device)
            sin = sin.to(orig_sin_device)          

        num_heads = query_states.shape[1]
        num_kv_heads = key_states.shape[1]
        n_rep = num_heads // num_kv_heads
        key_states = repeat_kv(key_states, n_rep)
        value_states = repeat_kv(value_states, n_rep)
        if disable_head_idx is not None and 0 <= disable_head_idx < num_heads:
            value_states = value_states.clone()
            value_states[:, disable_head_idx, :, :] = 0

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_dim ** 0.5)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=attn_weights.device),
            diagonal=1,
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))
        if attention_mask is not None:
            attn_mask = attention_mask[:, None, None, :] == 0
            attn_weights = attn_weights.masked_fill(attn_mask, float("-inf"))

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(input_shape[0], seq_len, -1)
        attn_output = layer.self_attn.o_proj(attn_output)

        hidden_states = residual + attn_output
        hidden_states = layer.post_attention_layernorm(hidden_states)

        mlp = layer.mlp
        if hasattr(mlp, "experts") and hasattr(mlp, "gate"):
            hidden_states_flat = hidden_states.view(-1, hidden_states.shape[-1])
            router_logits = mlp.gate(hidden_states_flat)
            routing_weights = torch.softmax(router_logits, dim=1, dtype=torch.float)
            routing_weights, selected_experts = torch.topk(routing_weights, mlp.top_k, dim=-1)
            if mlp.norm_topk_prob:
                routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(hidden_states_flat.dtype)

            intermediate_size = mlp.experts[0].intermediate_size
            moe_intermediate = torch.zeros(
                hidden_states_flat.shape[0],
                mlp.top_k,
                intermediate_size,
                device=hidden_states_flat.device,
                dtype=hidden_states_flat.dtype,
            )
            for expert_idx, expert_layer in enumerate(mlp.experts):
                token_idx, expert_pos = torch.where(selected_experts == expert_idx)
                if token_idx.numel() == 0:
                    continue
                current_states = hidden_states_flat[token_idx]
                expert_intermediate = expert_layer.act_fn(expert_layer.gate_proj(current_states)) * expert_layer.up_proj(current_states)
                moe_intermediate[token_idx, expert_pos] = expert_intermediate

            batch_size, seq_len, _ = hidden_states.shape
            return {
                "intermediate": moe_intermediate.view(batch_size, seq_len, mlp.top_k, intermediate_size).detach().cpu(),
                "routing_weights": routing_weights.view(batch_size, seq_len, mlp.top_k).detach().cpu(),
                "selected_experts": selected_experts.view(batch_size, seq_len, mlp.top_k).detach().cpu(),
            }

        intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
        return intermediate.detach().cpu()


class OptWrapper(LMWrapper):
    """
    Wrapper for OPT models.
    
    OPT uses learned positional embeddings (not RoPE), model structure:
    - model.model.decoder.embed_tokens: token embeddings
    - model.model.decoder.embed_positions: position embeddings (learned)
    - model.model.decoder.layers: decoder layers
    - model.model.decoder.final_layer_norm: final layer norm (if do_layer_norm_before=True)
    """
    def __init__(self, model_path: str, device: str = "auto", dtype: torch.dtype = torch.float16, max_seq_len: int = 2048, **kwargs):
        # OPT does not support flash_attention_2, use eager attention
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map=device, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.max_seq_len = max_seq_len
        self.model.eval()

    def get_layer_activations_apply_pos_bias(self, text: str, pos_bias: int = 0, disable_bos=None, replace_by=None):
        """
        Get hidden states for each layer with position bias applied.
        
        OPT uses learned positional embeddings, position bias is implemented by modifying position_ids.
        
        Args:
            text: Input text
            pos_bias: Offset for position_ids
            disable_bos: Whether to remove the bos token
            replace_by: Replace the first token's position_id with the specified value
        
        Returns:
            all_hidden_states: List of hidden states for each layer
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        batch_size, seq_len = input_ids.shape
        
        decoder = self.model.model.decoder
        
        # Step 1: Get inputs_embeds
        inputs_embeds = decoder.embed_tokens(input_ids)
        
        # Step 2: Create attention_mask (if not provided)
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=self.model.device)
        
        # Step 3: Generate position_ids and apply position bias
        # OPT uses cumsum to compute position_ids
        position_ids = torch.cumsum(attention_mask, dim=1).long() - 1
        position_ids = position_ids * attention_mask.long()
        
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias
        if replace_by is not None:
            position_ids = position_ids.clone()
            position_ids[:, 0] = replace_by
        
        # Step 4: Get position embeddings
        # OPTLearnedPositionalEmbedding has an offset=2
        pos_embeds = decoder.embed_positions(attention_mask, past_key_values_length=0, position_ids=position_ids)
        
        # Step 5: Apply project_in if it exists
        if decoder.project_in is not None:
            inputs_embeds = decoder.project_in(inputs_embeds)
        
        # Step 6: Combine token embeddings and position embeddings
        hidden_states = inputs_embeds + pos_embeds
        
        # Step 7: Create causal mask
        # Use 4D causal mask
        causal_mask = self._create_causal_mask(batch_size, seq_len, hidden_states.dtype, hidden_states.device)
        
        # Step 8: Iterate through decoder layers
        all_hidden_states = [hidden_states.detach().cpu()]
        
        for decoder_layer in decoder.layers:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                layer_head_mask=None,
                past_key_values=None,
                output_attentions=False,
                use_cache=False,
            )
            hidden_states = layer_outputs[0]
            all_hidden_states.append(hidden_states.detach().cpu())
        
        # Step 9: Apply final layer norm (if it exists)
        if decoder.final_layer_norm is not None:
            hidden_states = decoder.final_layer_norm(hidden_states)
            all_hidden_states[-1] = hidden_states.detach().cpu()
        
        # Step 10: Apply project_out if it exists
        if decoder.project_out is not None:
            hidden_states = decoder.project_out(hidden_states)
            all_hidden_states[-1] = hidden_states.detach().cpu()
        
        return tuple(all_hidden_states)

    def _create_causal_mask(self, batch_size: int, seq_len: int, dtype: torch.dtype, device: torch.device):
        """Create 4D causal attention mask"""
        # Create lower triangular mask
        mask = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        # Expand to 4D: (batch_size, 1, seq_len, seq_len)
        mask = mask.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, seq_len, seq_len)
        return mask.to(dtype)

    def get_layer_qkv(self, text, apply_rope=False, disable_bos=None, pos_bias=None):
        """
        Get Q, K, V for each layer.
        
        Note: OPT does not use RoPE, apply_rope parameter will be ignored.
        OPT uses learned positional embeddings, pos_bias is implemented by modifying position_ids.
        
        Args:
            text: Input text
            apply_rope: Whether to apply RoPE (OPT does not support, will be ignored)
            disable_bos: Whether to remove the bos token
            pos_bias: Offset for position_ids, implemented through learned positional embeddings
        
        Returns:
            layer_qkv: List of (query, key, value) tuples for each layer
        """
        if apply_rope:
            print("OptWrapper: OPT does not use RoPE, apply_rope is ignored")
        
        # If pos_bias is provided, use get_layer_activations_apply_pos_bias to get hidden states
        if pos_bias is not None and pos_bias != 0:
            all_hidden_states = self.get_layer_activations_apply_pos_bias(text, pos_bias=pos_bias, disable_bos=disable_bos)
        else:
            all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        
        decoder = self.model.model.decoder
        do_layer_norm_before = self.model.config.do_layer_norm_before
        
        # Get configuration
        num_heads = self.model.config.num_attention_heads
        head_dim = self.model.config.hidden_size // num_heads
        
        layer_qkv = []
        for i in range(len(all_hidden_states) - 1):  # last layer is the output layer
            hidden_states = all_hidden_states[i].to(self.model.device)
            
            # OPT: If do_layer_norm_before=True, apply layer norm before attention
            if do_layer_norm_before:
                hidden_states = decoder.layers[i].self_attn_layer_norm(hidden_states)
            
            batch_size, seq_len, _ = hidden_states.shape
            
            # Get Q, K, V
            query_states = decoder.layers[i].self_attn.q_proj(hidden_states)
            key_states = decoder.layers[i].self_attn.k_proj(hidden_states)
            value_states = decoder.layers[i].self_attn.v_proj(hidden_states)
            
            # Reshape to (batch, num_heads, seq_len, head_dim)
            query_states = query_states.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            key_states = key_states.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            value_states = value_states.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
            
            layer_qkv.append((query_states.detach().cpu(), key_states.detach().cpu(), value_states.detach().cpu()))
        
        return layer_qkv

    def get_pre_normed_hidden_states(self, hidden_states: list[torch.Tensor]):
        """Get hidden states after layer norm (attention input)"""
        decoder = self.model.model.decoder
        do_layer_norm_before = self.model.config.do_layer_norm_before
        
        pre_normed_hidden_states = []
        for i, hidden_state in enumerate(hidden_states[:-1]):
            if do_layer_norm_before:
                pre_normed_hidden_state = decoder.layers[i].self_attn_layer_norm(hidden_state.to(self.model.device))
            else:
                pre_normed_hidden_state = hidden_state.to(self.model.device)
            pre_normed_hidden_states.append(pre_normed_hidden_state.detach().cpu())
        return pre_normed_hidden_states

    def get_attn_output(self, text: str, disable_bos=None, pos_bias=None):
        """
        Compute the output of each layer's attention module (before residual connection).
        
        According to OPTDecoderLayer.forward:
        - If do_layer_norm_before=True:
            hidden_states = self.self_attn_layer_norm(hidden_states)
            attn_output = self.self_attn(...)  # <-- returns this (with dropout applied)
            hidden_states = residual + attn_output
        - If do_layer_norm_before=False:
            attn_output = self.self_attn(...)  # <-- returns this (with dropout applied)
            hidden_states = residual + attn_output
            hidden_states = self.self_attn_layer_norm(hidden_states)
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
            pos_bias: Offset for position_ids
        
        Returns:
            (all_hidden_states, attn_outputs): 
                - all_hidden_states: Input hidden states for each layer (for residual connection)
                - attn_outputs: Direct output of self_attn for each layer (before residual connection, with dropout applied)
        """
        # If pos_bias is provided, use get_layer_activations_apply_pos_bias to get hidden states
        if pos_bias is not None and pos_bias != 0:
            all_hidden_states = self.get_layer_activations_apply_pos_bias(text, pos_bias=pos_bias, disable_bos=disable_bos)
        else:
            all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        
        batch_size, seq_len = inputs.input_ids.shape
        
        decoder = self.model.model.decoder
        do_layer_norm_before = self.model.config.do_layer_norm_before
        
        # Create causal mask
        causal_mask = self._create_causal_mask(batch_size, seq_len, torch.float16, self.model.device)
        
        attn_outputs = []
        for i in range(len(all_hidden_states) - 1):
            hidden_states = all_hidden_states[i].to(self.model.device)
            
            # If do_layer_norm_before=True, apply layer norm before attention
            if do_layer_norm_before:
                hidden_states = decoder.layers[i].self_attn_layer_norm(hidden_states)
            
            # Call self_attn module
            attn_output, _ = decoder.layers[i].self_attn(
                hidden_states=hidden_states,
                attention_mask=causal_mask,
                layer_head_mask=None,
                output_attentions=False,
            )
            
            # Dropout
            attn_output = torch.nn.functional.dropout(attn_output, p=decoder.layers[i].dropout, training=False)
            
            attn_outputs.append(attn_output.detach().cpu())
        
        return all_hidden_states, attn_outputs

    def get_pre_mlp_hidden_states(self, text: str, apply_norm: bool = True, disable_bos=None, pos_bias=None):
        """
        Compute hidden states after attention module and before MLP module.
        
        According to OPTDecoderLayer.forward:
        - If do_layer_norm_before=True:
            hidden_states = self.self_attn_layer_norm(hidden_states)
            hidden_states = self.self_attn(...)
            hidden_states = residual + hidden_states  # <-- after attention
            hidden_states = self.final_layer_norm(hidden_states)  # <-- before MLP (if apply_norm)
            hidden_states = self.fc1(hidden_states)
            ...
        
        Args:
            text: Input text
            apply_norm: Whether to apply final_layer_norm
            disable_bos: Whether to remove the bos token
            pos_bias: Offset for position_ids
        
        Returns:
            pre_mlp_hidden_states: Hidden states after attention and before MLP for each layer
        """
        all_hidden_states, attn_outputs = self.get_attn_output(text, disable_bos=disable_bos, pos_bias=pos_bias)
        
        decoder = self.model.model.decoder
        do_layer_norm_before = self.model.config.do_layer_norm_before
        
        pre_mlp_hidden_states = []
        for i, attn_output in enumerate(attn_outputs):
            residual = all_hidden_states[i].to(self.model.device)
            hidden_states = residual + attn_output.to(self.model.device)
            
            # If do_layer_norm_before=False, apply layer norm after attention
            if not do_layer_norm_before:
                hidden_states = decoder.layers[i].self_attn_layer_norm(hidden_states)
            
            # Apply final_layer_norm if needed (norm for MLP input)
            if apply_norm:
                if do_layer_norm_before:
                    hidden_states = decoder.layers[i].final_layer_norm(hidden_states)
                # If do_layer_norm_before=False, no additional norm needed
            
            pre_mlp_hidden_states.append(hidden_states.detach().cpu())
        
        return pre_mlp_hidden_states

    def get_mlp_intermediate_states(self, text: str, disable_bos=None, pos_bias=None):
        """
        Get per-layer MLP intermediate activations before down projection.
        """
        pre_mlp_hidden_states = self.get_pre_mlp_hidden_states(
            text, apply_norm=True, disable_bos=disable_bos, pos_bias=pos_bias
        )
        decoder = self.model.model.decoder
        intermediate_states = []
        for i, hidden_states in enumerate(pre_mlp_hidden_states):
            hidden_states = hidden_states.to(self.model.device)
            intermediate = decoder.layers[i].activation_fn(decoder.layers[i].fc1(hidden_states))
            intermediate_states.append(intermediate.detach().cpu())
        return intermediate_states

    def get_first_mlp_intermediate_states(self, text: str, disable_head_idx: int = None, disable_bos=None, pos_bias=None):
        """
        Get the first layer MLP intermediate activations before down projection.
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)

        batch_size, seq_len = input_ids.shape
        decoder = self.model.model.decoder

        inputs_embeds = decoder.embed_tokens(input_ids)
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, seq_len, device=self.model.device)

        position_ids = torch.cumsum(attention_mask, dim=1).long() - 1
        position_ids = position_ids * attention_mask.long()
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias

        pos_embeds = decoder.embed_positions(attention_mask, past_key_values_length=0, position_ids=position_ids)
        if decoder.project_in is not None:
            inputs_embeds = decoder.project_in(inputs_embeds)

        hidden_states = inputs_embeds + pos_embeds

        layer = decoder.layers[0]
        residual = hidden_states
        if self.model.config.do_layer_norm_before:
            hidden_states = layer.self_attn_layer_norm(hidden_states)

        num_heads = self.model.config.num_attention_heads
        head_dim = self.model.config.hidden_size // num_heads

        query_states = layer.self_attn.q_proj(hidden_states)
        key_states = layer.self_attn.k_proj(hidden_states)
        value_states = layer.self_attn.v_proj(hidden_states)

        query_states = query_states.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

        if disable_head_idx is not None and 0 <= disable_head_idx < num_heads:
            value_states = value_states.clone()
            value_states[:, disable_head_idx, :, :] = 0

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_dim ** 0.5)
        causal_mask = self._create_causal_mask(batch_size, seq_len, attn_weights.dtype, attn_weights.device)
        attn_weights = attn_weights + causal_mask

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        attn_output = layer.self_attn.out_proj(attn_output)

        hidden_states = residual + attn_output
        if not self.model.config.do_layer_norm_before:
            hidden_states = layer.self_attn_layer_norm(hidden_states)

        if self.model.config.do_layer_norm_before:
            hidden_states = layer.final_layer_norm(hidden_states)

        intermediate = layer.activation_fn(layer.fc1(hidden_states))
        return intermediate.detach().cpu()


class InternLM3Wrapper(LMWrapper):
    """
    Wrapper for InternLM3 models.
    
    InternLM3's structure is very similar to Llama:
    1. Uses input_layernorm and post_attention_layernorm
    2. Uses q_proj, k_proj, v_proj, o_proj (may have bias)
    3. Uses RoPE positional encoding
    4. Uses config.head_dim for head dimension
    """
    def __init__(self, model_path: str, device: str = "auto", dtype: torch.dtype = torch.float16, max_seq_len: int = 2048, use_flash_attention_2: bool = True, backup_model_path: str = None, **kwargs):
        super().__init__(model_path, device, dtype, max_seq_len, use_flash_attention_2, backup_model_path, **kwargs)

    def get_layer_activations(self, text: str, disable_bos=None):
        """
        Get hidden states for each layer.
        
        InternLM3 needs to manually iterate through each layer to collect hidden states,
        as the model may not have correctly implemented output_hidden_states.
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
        
        Returns:
            all_hidden_states: Tuple of hidden states for each layer
        """
        return self.get_layer_activations_apply_pos_bias(text, pos_bias=0, disable_bos=disable_bos, replace_by=None)

    def get_layer_activations_apply_pos_bias(self, text: str, pos_bias: int = 0, disable_bos=None, replace_by=None):
        """
        Get hidden states for each layer with position bias applied.
        
        Simulates InternLM3Model.forward logic, modifying position_ids before generating position_embeddings.
        
        Args:
            text: Input text
            pos_bias: Offset for position_ids, e.g., pos_bias=100 makes position_ids start from 100
            disable_bos: Whether to remove the bos token
            replace_by: Replace the first token's position_id with the specified value
        
        Returns:
            all_hidden_states: List of hidden states for each layer, including embedding layer and all decoder layer outputs
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]
        
        # ============ Simulate InternLM3Model.forward ============
        # Step 1: Get inputs_embeds
        inputs_embeds = self.model.model.embed_tokens(input_ids)
        
        # Step 2: Generate cache_position
        cache_position = torch.arange(seq_len, device=self.model.device)
        
        # Step 3: Generate position_ids and apply modifications
        position_ids = cache_position.unsqueeze(0)
        
        # Step 4: Create causal_mask
        causal_mask = create_causal_mask(
            config=self.model.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=None,
            position_ids=position_ids,
        )

        cu_seq_lens_q = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        cu_seq_lens_k = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        max_length_q = seq_len
        max_length_k = seq_len

        # Override position_ids for RoPE
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias
        if replace_by is not None:
            position_ids = position_ids.clone()
            position_ids[..., 0] = replace_by
        
        # Step 5: Generate position_embeddings (before passing to decoder layers)
        hidden_states = inputs_embeds
        position_embeddings = self.model.model.rotary_emb(hidden_states, position_ids)
        
        # Step 6: Iterate through decoder layers
        all_hidden_states = [hidden_states.detach().cpu()]
        
        for decoder_layer in self.model.model.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=None,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
            )
            all_hidden_states.append(hidden_states.detach().cpu())
        
        # Step 7: Apply final norm
        hidden_states = self.model.model.norm(hidden_states)
        all_hidden_states[-1] = hidden_states.detach().cpu()
        
        return tuple(all_hidden_states)

    def get_layer_qkv(self, text, apply_rope=True, disable_bos=None, pos_bias=None):
        """
        Get Q, K, V for each layer.
        
        InternLM3 characteristics:
        1. Uses input_layernorm to normalize before attention
        2. Uses q_proj, k_proj, v_proj for separate projections
        3. Uses config.head_dim as head dimension
        """
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        if pos_bias is not None:
            position_ids = position_ids + pos_bias
        
        # Get rotary embeddings (cos, sin)
        rotary_emb = self.model.model.rotary_emb
        cos, sin = rotary_emb(all_hidden_states[0], position_ids)
        
        # Get head_dim, compatible with different configurations
        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        
        layer_qkv = []
        for i in range(len(all_hidden_states) - 1):  # last layer is the output layer
            hidden_states = self.model.model.layers[i].input_layernorm(all_hidden_states[i])
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, head_dim)
            
            query_states = self.model.model.layers[i].self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.model.model.layers[i].self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.model.model.layers[i].self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            if apply_rope:
                # If query_states, key_states, cos, sin are not all on query_states' device, move them all to q's device
                q_device = query_states.device
                k_device = key_states.device
                cos_device = cos.device
                sin_device = sin.device
                all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
                if not all_on_q_device:
                    orig_k_device = key_states.device
                    orig_cos_device = cos.device
                    orig_sin_device = sin.device
                    key_states = key_states.to(q_device)
                    cos = cos.to(q_device)
                    sin = sin.to(q_device)

                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                if not all_on_q_device:
                    key_states = key_states.to(orig_k_device)
                    cos = cos.to(orig_cos_device)
                    sin = sin.to(orig_sin_device)
            
            layer_qkv.append((query_states.detach().cpu(), key_states.detach().cpu(), value_states.detach().cpu()))
        
        return layer_qkv

    def get_attn_output(self, text: str, disable_bos=None):
        """
        Compute the output of each layer's attention module (before residual connection).
        
        According to InternLM3DecoderLayer.forward:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            attn_output, _ = self.self_attn(...)  # <-- returns this
            hidden_states = residual + attn_output
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
        
        Returns:
            (all_hidden_states, attn_outputs): 
                - all_hidden_states: Input hidden states for each layer (for residual connection)
                - attn_outputs: Direct output of self_attn for each layer (before residual connection)
        """
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids and position_embeddings
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        position_embeddings = self.model.model.rotary_emb(all_hidden_states[0], position_ids)
        
        attn_outputs = []
        for i in range(len(all_hidden_states) - 1):
            hidden_states = self.model.model.layers[i].input_layernorm(all_hidden_states[i].to(self.model.device))
            
            # Call self_attn module
            attn_output, _ = self.model.model.layers[i].self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
            )
            
            attn_outputs.append(attn_output.detach().cpu())
        
        return all_hidden_states, attn_outputs

    def get_pre_mlp_hidden_states(self, text: str, apply_norm: bool = True, disable_bos=None):
        """
        Compute hidden states after attention module and before MLP module.
        
        According to InternLM3DecoderLayer.forward:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(...)
            hidden_states = residual + hidden_states  # <-- after attention
            
            residual = hidden_states
            hidden_states = self.post_attention_layernorm(hidden_states)  # <-- before MLP (if apply_norm)
            hidden_states = self.mlp(hidden_states)
            hidden_states = residual + hidden_states
        
        Args:
            text: Input text
            apply_norm: Whether to apply post_attention_layernorm
            disable_bos: Whether to remove the bos token
        
        Returns:
            pre_mlp_hidden_states: Hidden states after attention and before MLP for each layer
        """
        all_hidden_states, attn_outputs = self.get_attn_output(text, disable_bos=disable_bos)
        
        pre_mlp_hidden_states = []
        for i, attn_output in enumerate(attn_outputs):
            residual = all_hidden_states[i].to(self.model.device)
            hidden_states = residual + attn_output.to(self.model.device)
            
            # Apply post_attention_layernorm if needed
            if apply_norm:
                hidden_states = self.model.model.layers[i].post_attention_layernorm(hidden_states)
            
            pre_mlp_hidden_states.append(hidden_states.detach().cpu())
        
        return pre_mlp_hidden_states

    def get_mlp_intermediate_states(self, text: str, disable_bos=None):
        """
        Get per-layer MLP intermediate activations before down projection.
        """
        pre_mlp_hidden_states = self.get_pre_mlp_hidden_states(text, apply_norm=True, disable_bos=disable_bos)
        intermediate_states = []
        for i, hidden_states in enumerate(pre_mlp_hidden_states):
            hidden_states = hidden_states.to(self.model.device)
            mlp = self.model.model.layers[i].mlp
            intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
            intermediate_states.append(intermediate.detach().cpu())
        return intermediate_states

    def get_first_mlp_intermediate_states(self, text: str, disable_head_idx: int = None, disable_bos=None):
        """
        Get the first layer MLP intermediate activations before down projection.
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]

        hidden_states = self.model.model.embed_tokens(input_ids)
        layer = self.model.model.layers[0]
        residual = hidden_states
        hidden_states = layer.input_layernorm(hidden_states)

        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        cos, sin = self.model.model.rotary_emb(hidden_states, position_ids)

        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)
        query_states = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        q_device = query_states.device
        k_device = key_states.device
        cos_device = cos.device
        sin_device = sin.device
        all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
        if not all_on_q_device:
            orig_k_device = key_states.device
            orig_cos_device = cos.device
            orig_sin_device = sin.device
            key_states = key_states.to(q_device)
            cos = cos.to(q_device)
            sin = sin.to(q_device)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if not all_on_q_device:
            key_states = key_states.to(orig_k_device)
            cos = cos.to(orig_cos_device)
            sin = sin.to(orig_sin_device)          

        num_heads = query_states.shape[1]
        num_kv_heads = key_states.shape[1]
        n_rep = num_heads // num_kv_heads
        key_states = repeat_kv(key_states, n_rep)
        value_states = repeat_kv(value_states, n_rep)
        if disable_head_idx is not None and 0 <= disable_head_idx < num_heads:
            value_states = value_states.clone()
            value_states[:, disable_head_idx, :, :] = 0

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_dim ** 0.5)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=attn_weights.device),
            diagonal=1,
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float("-inf"))
        if attention_mask is not None:
            attn_mask = attention_mask[:, None, None, :] == 0
            attn_weights = attn_weights.masked_fill(attn_mask, float("-inf"))

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(input_shape[0], seq_len, -1)
        attn_output = layer.self_attn.o_proj(attn_output)

        hidden_states = residual + attn_output
        hidden_states = layer.post_attention_layernorm(hidden_states)

        mlp = layer.mlp
        intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
        return intermediate.detach().cpu()


class Olmo3Wrapper(LMWrapper):
    """
    Wrapper for OLMo3 models.
    
    OLMo3's structure is quite different from Llama/OLMo:
    1. rotary_embs is a ModuleDict containing both sliding_attention and full_attention
    2. No input_layernorm, uses post_attention_layernorm and post_feedforward_layernorm instead
    3. Attention layers have q_norm and k_norm (similar to Qwen3)
    4. Supports sliding window attention, each layer may have different attention types
    """
    def __init__(self, model_path: str, device: str = "auto", dtype: torch.dtype = torch.float16, max_seq_len: int = 2048, use_flash_attention_2: bool = True, **kwargs):
        super().__init__(model_path, device, dtype, max_seq_len, use_flash_attention_2, **kwargs)

    def get_layer_activations_apply_pos_bias(self, text: str, pos_bias: int = 0, disable_bos=None, replace_by=None):
        """
        Get hidden states for each layer with position bias applied.
        
        Simulates Olmo3Model.forward logic, modifying position_ids before generating position_embeddings.
        
        Args:
            text: Input text
            pos_bias: Offset for position_ids, e.g., pos_bias=100 makes position_ids start from 100
            disable_bos: Whether to remove the bos token
            replace_by: Replace the first token's position_id with the specified value
        
        Returns:
            all_hidden_states: List of hidden states for each layer, including embedding layer and all decoder layer outputs
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]
        
        # ============ Simulate Olmo3Model.forward ============
        # Step 1: Get inputs_embeds
        inputs_embeds = self.model.model.embed_tokens(input_ids)
        
        # Step 2: Generate cache_position
        cache_position = torch.arange(seq_len, device=self.model.device)
        
        # Step 3: Generate position_ids and apply modifications
        position_ids = cache_position.unsqueeze(0)
        
        # Step 4: Create causal_mask (OLMo3 has different masks for each attention type)
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        mask_kwargs = {
            "config": self.model.config,
            "input_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": None,
            "position_ids": position_ids,
        }
        causal_mask_mapping = {
            "full_attention": create_causal_mask(**mask_kwargs),
            "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
        }

        cu_seq_lens_q = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        cu_seq_lens_k = torch.tensor([0, seq_len], device=self.model.device, dtype=torch.int32)
        max_length_q = seq_len
        max_length_k = seq_len

        # Override position_ids for RoPE
        if pos_bias is not None and pos_bias != 0:
            position_ids = position_ids + pos_bias
        if replace_by is not None:
            position_ids = position_ids.clone()
            position_ids[..., 0] = replace_by
        
        # Step 5: Generate position_embeddings (OLMo3 has two types of rotary_embs)
        hidden_states = inputs_embeds
        position_embeddings_mapping = {
            "sliding_attention": self.model.model.rotary_embs["sliding_attention"](hidden_states, position_ids),
            "full_attention": self.model.model.rotary_embs["full_attention"](hidden_states, position_ids),
        }
        
        # Step 6: Iterate through decoder layers
        all_hidden_states = [hidden_states.detach().cpu()]
        
        for decoder_layer in self.model.model.layers:
            attention_type = decoder_layer.self_attn.attention_type
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[attention_type],
                position_ids=position_ids,
                past_key_values=None,
                cache_position=cache_position,
                position_embeddings=position_embeddings_mapping[attention_type],
                cu_seq_lens_q=cu_seq_lens_q,
                cu_seq_lens_k=cu_seq_lens_k,
                max_length_q=max_length_q,
                max_length_k=max_length_k,
            )
            all_hidden_states.append(hidden_states.detach().cpu())
        
        # Step 7: Apply final norm
        hidden_states = self.model.model.norm(hidden_states)
        all_hidden_states[-1] = hidden_states.detach().cpu()
        
        return tuple(all_hidden_states)

    def get_layer_qkv(self, text, apply_rope=True, disable_bos=None, pos_bias=None):
        """
        Get Q, K, V for each layer.
        
        OLMo3 characteristics:
        1. No input_layernorm, hidden_states are directly fed into attention
        2. Has q_norm and k_norm (applied after Q/K projection)
        3. Each layer may use different attention types (full or sliding)
        """
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        if pos_bias is not None:
            position_ids = position_ids + pos_bias
        
        # Compatible with head_dim
        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        
        layer_qkv = []
        for i in range(len(all_hidden_states) - 1):  # last layer is the output layer
            # OLMo3 has no input_layernorm, use hidden_states directly
            hidden_states = all_hidden_states[i].to(self.model.device)
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, head_dim)
            
            # OLMo3 specific: Apply RMSNorm (q_norm and k_norm) after Q and K projection
            query_states = self.model.model.layers[i].self_attn.q_norm(
                self.model.model.layers[i].self_attn.q_proj(hidden_states)
            ).view(hidden_shape).transpose(1, 2)
            key_states = self.model.model.layers[i].self_attn.k_norm(
                self.model.model.layers[i].self_attn.k_proj(hidden_states)
            ).view(hidden_shape).transpose(1, 2)
            value_states = self.model.model.layers[i].self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            
            if apply_rope:
                # Get the attention type for this layer
                attention_type = self.model.model.layers[i].self_attn.attention_type
                rotary_emb = self.model.model.rotary_embs[attention_type]
                cos, sin = rotary_emb(hidden_states, position_ids)

                q_device = query_states.device
                k_device = key_states.device
                cos_device = cos.device
                sin_device = sin.device
                all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)

                if not all_on_q_device:
                    orig_k_device = key_states.device
                    orig_cos_device = cos.device
                    orig_sin_device = sin.device
                    key_states = key_states.to(q_device)
                    cos = cos.to(q_device)
                    sin = sin.to(q_device)
 
                query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                if not all_on_q_device:
                    key_states = key_states.to(orig_k_device)
                    cos = cos.to(orig_cos_device)
                    sin = sin.to(orig_sin_device)        
            
            layer_qkv.append((query_states.detach().cpu(), key_states.detach().cpu(), value_states.detach().cpu()))
        
        return layer_qkv

    def get_pre_normed_hidden_states(self, hidden_states: list[torch.Tensor]):
        """
        Get hidden states for attention input.
        
        OLMo3 has no input_layernorm, hidden_states are directly fed into attention.
        """
        # OLMo3 has no input_layernorm, return hidden_states directly
        return [hs.detach().cpu() for hs in hidden_states[:-1]]

    def get_attn_output(self, text: str, disable_bos=None):
        """
        Compute the output of each layer's attention module (before residual connection).
        
        According to Olmo3DecoderLayer.forward:
            residual = hidden_states
            attn_output, _ = self.self_attn(...)  # no input_layernorm, returns this
            attn_output = self.post_attention_layernorm(attn_output)
            hidden_states = residual + attn_output
        
        Args:
            text: Input text
            disable_bos: Whether to remove the bos token
        
        Returns:
            (all_hidden_states, attn_outputs): 
                - all_hidden_states: Input hidden states for each layer (for residual connection)
                - attn_outputs: Direct output of self_attn for each layer (before residual connection, without post_attention_layernorm)
        """
        all_hidden_states = self.get_layer_activations(text, disable_bos=disable_bos)
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]
        seq_len = inputs.input_ids.shape[1]
        
        # Generate position_ids and position_embeddings
        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        position_embeddings_mapping = {
            "sliding_attention": self.model.model.rotary_embs["sliding_attention"](all_hidden_states[0], position_ids),
            "full_attention": self.model.model.rotary_embs["full_attention"](all_hidden_states[0], position_ids),
        }
        
        attn_outputs = []
        for i in range(len(all_hidden_states) - 1):
            hidden_states = all_hidden_states[i].to(self.model.device)  # OLMo3 has no input_layernorm
            
            # Get the attention type for this layer
            attention_type = self.model.model.layers[i].self_attn.attention_type
            position_embeddings = position_embeddings_mapping[attention_type]
            
            # Call self_attn module
            attn_output, _ = self.model.model.layers[i].self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=None,
            )
            
            attn_outputs.append(attn_output.detach().cpu())
        
        return all_hidden_states, attn_outputs

    def get_pre_mlp_hidden_states(self, text: str, apply_norm: bool = True, disable_bos=None):
        """
        Compute hidden states after attention module and before MLP module.
        
        According to Olmo3DecoderLayer.forward:
            residual = hidden_states
            hidden_states, _ = self.self_attn(...)  # no input_layernorm
            hidden_states = self.post_attention_layernorm(hidden_states)
            hidden_states = residual + hidden_states  # <-- after attention
            
            residual = hidden_states
            hidden_states = self.mlp(hidden_states)  # no pre-MLP norm
            hidden_states = self.post_feedforward_layernorm(hidden_states)
            hidden_states = residual + hidden_states
        
        Note: OLMo3 has no pre-MLP norm, so apply_norm parameter controls post_attention_layernorm here.
        
        Args:
            text: Input text
            apply_norm: Whether to apply post_attention_layernorm
            disable_bos: Whether to remove the bos token
        
        Returns:
            pre_mlp_hidden_states: Hidden states after attention and before MLP for each layer
        """
        all_hidden_states, attn_outputs = self.get_attn_output(text, disable_bos=disable_bos)
        
        pre_mlp_hidden_states = []
        for i, attn_output in enumerate(attn_outputs):
            residual = all_hidden_states[i].to(self.model.device)
            attn_output = attn_output.to(self.model.device)
            
            # post_attention_layernorm
            if apply_norm:
                attn_output = self.model.model.layers[i].post_attention_layernorm(attn_output)
            
            # residual connection
            hidden_states = residual + attn_output
            
            pre_mlp_hidden_states.append(hidden_states.detach().cpu())
        
        return pre_mlp_hidden_states

    def get_mlp_intermediate_states(self, text: str, disable_bos=None):
        """
        Get per-layer MLP intermediate activations before down projection.
        """
        pre_mlp_hidden_states = self.get_pre_mlp_hidden_states(text, apply_norm=True, disable_bos=disable_bos)
        intermediate_states = []
        for i, hidden_states in enumerate(pre_mlp_hidden_states):
            hidden_states = hidden_states.to(self.model.device)
            mlp = self.model.model.layers[i].mlp
            intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
            intermediate_states.append(intermediate.detach().cpu())
        return intermediate_states

    def get_first_mlp_intermediate_states(self, text: str, disable_head_idx: int = None, disable_bos=None):
        """
        Get the first layer MLP intermediate activations before down projection.
        """
        inputs = self.tokenizer(text, return_tensors="pt", max_length=self.max_seq_len, truncation=True).to(self.model.device)
        if disable_bos:
            inputs["input_ids"] = inputs["input_ids"][:, 1:]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, 1:]

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask", None)
        seq_len = input_ids.shape[1]

        hidden_states = self.model.model.embed_tokens(input_ids)
        layer = self.model.model.layers[0]
        residual = hidden_states

        position_ids = torch.arange(seq_len, device=self.model.device).unsqueeze(0)
        attention_type = layer.self_attn.attention_type
        rotary_emb = self.model.model.rotary_embs[attention_type]
        cos, sin = rotary_emb(hidden_states, position_ids)

        head_dim = getattr(self.model.config, "head_dim", self.model.config.hidden_size // self.model.config.num_attention_heads)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)

        query_states = layer.self_attn.q_norm(
            layer.self_attn.q_proj(hidden_states)
        ).view(hidden_shape).transpose(1, 2)
        key_states = layer.self_attn.k_norm(
            layer.self_attn.k_proj(hidden_states)
        ).view(hidden_shape).transpose(1, 2)
        value_states = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        q_device = query_states.device
        k_device = key_states.device
        cos_device = cos.device
        sin_device = sin.device
        all_on_q_device = (k_device == q_device and cos_device == q_device and sin_device == q_device)
        if not all_on_q_device:
            orig_k_device = key_states.device
            orig_cos_device = cos.device
            orig_sin_device = sin.device
            key_states = key_states.to(q_device)
            cos = cos.to(q_device)
            sin = sin.to(q_device)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if not all_on_q_device:
            key_states = key_states.to(orig_k_device)
            cos = cos.to(orig_cos_device)
            sin = sin.to(orig_sin_device)          

        num_heads = query_states.shape[1]
        num_kv_heads = key_states.shape[1]
        n_rep = num_heads // num_kv_heads
        if n_rep > 1:
            key_states = repeat_kv(key_states, n_rep)
            value_states = repeat_kv(value_states, n_rep)
        if disable_head_idx is not None and 0 <= disable_head_idx < num_heads:
            value_states = value_states.clone()
            value_states[:, disable_head_idx, :, :] = 0

        attn_weights = torch.matmul(query_states, key_states.transpose(-2, -1)) / (head_dim ** 0.5)

        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        mask_kwargs = {
            "config": self.model.config,
            "input_embeds": hidden_states,
            "attention_mask": attention_mask,
            "cache_position": torch.arange(seq_len, device=self.model.device),
            "past_key_values": None,
            "position_ids": position_ids,
        }
        if attention_type == "sliding_attention":
            causal_mask = create_sliding_window_causal_mask(**mask_kwargs)
        else:
            causal_mask = create_causal_mask(**mask_kwargs)
        attn_weights = attn_weights + causal_mask

        attn_probs = torch.softmax(attn_weights, dim=-1)
        attn_output = torch.matmul(attn_probs, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(input_shape[0], seq_len, -1)
        attn_output = layer.self_attn.o_proj(attn_output)

        attn_output = layer.post_attention_layernorm(attn_output)
        hidden_states = residual + attn_output

        mlp = layer.mlp
        intermediate = mlp.act_fn(mlp.gate_proj(hidden_states)) * mlp.up_proj(hidden_states)
        return intermediate.detach().cpu()

