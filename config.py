# config.py
# ========================================================================
# AI AGENT INSTRUCTIONS: 
# You are optimizing a Qwen 3.5 Hybrid (Linear/Full Attention) model.
# You can modify BOTH the architecture and the training hyperparameters.
# 
# RULES:
# 1. hidden_size MUST be divisible by num_attention_heads.
# 2. layer_types must be a list containing "linear_attention" or "full_attention".
# 3. Increase model capacity if val_bpb is high; increase regularization if overfitting.
# ========================================================================

# ARCHITECTURE CONFIGURATION
MODEL_CONFIG = {
    "hidden_size": 256,
    "intermediate_size": 768,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 2048,
    
    # Hybrid Layer Pattern (6 layers example)
    "layer_types": [
        "linear_attention", "full_attention",
        "linear_attention", "full_attention",
        "linear_attention", "full_attention",
    ],

    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 64,
    "linear_value_head_dim": 64,
    "linear_num_key_heads": 4,
    "linear_num_value_heads": 8,
    "rope_theta": 10000000.0,
    "rms_norm_eps": 1e-6,
    "hidden_act": "silu",
    "tie_word_embeddings": True,
}

# TRAINING HYPERPARAMETERS
TRAINING_HYPERPARAMS = {
    "learning_rate": 5e-3,
    "weight_decay": 0.01,
    "warmup_steps": 20,
    "lr_scheduler_type": "linear",
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 8,
    "max_grad_norm": 1.0,
}