_base_ = ["./semseg-pt-v3m1-0-image.py"]

# Single RTX 4090 (24GB) training overrides
# Verified on full ScanNetV2:
# - bs=6 OOMed at step 490 when 6 max-point scenes hit the same batch (22.8 GB > 23.5 GB)
# - bs=4 peaks at ~14.5 GB / 23.5 GB (~400k pts), leaving ~9 GB headroom (OOM-safe)
batch_size = 4
num_worker = 12  # matches 16C 62GB host
empty_cache = False
empty_cache_per_epoch = True
enable_amp = True
wandb_project = None  # disable interactive wandb login; TensorBoard logs still saved

# AdamW lr scaled for bs=4 (1/3 of default bs=12, sqrt scaling: 0.006 / sqrt(3) ~= 0.003)
optimizer = dict(type="AdamW", lr=0.003, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.003, 0.0003],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword=r"img_enc|block", lr=0.0003)]
