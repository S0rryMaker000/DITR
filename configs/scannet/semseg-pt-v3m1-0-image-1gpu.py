_base_ = ["./semseg-pt-v3m1-0-image.py"]

# Single RTX 4090 (24GB) training overrides
# Verified on full ScanNetV2: bs=6 peaks at 21.45 GB / 23.5 GB (~601k pts).
# Recommend running with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to prevent fragmentation OOM.
batch_size = 6
num_worker = 12  # matches 16C 62GB host
empty_cache = False
empty_cache_per_epoch = True
enable_amp = True
wandb_project = None  # disable interactive wandb login; TensorBoard logs still saved

# AdamW lr scaled for bs=6 (1/2 of default bs=12, sqrt scaling: 0.006 / sqrt(2) ~= 0.004)
optimizer = dict(type="AdamW", lr=0.004, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.004, 0.0004],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword=r"img_enc|block", lr=0.0004)]
