CONFIG = {
    # -------------------------------------------------------------------------
    # Data
    # -------------------------------------------------------------------------
    "source_data_dir": "/data/pavement2025/Original CQU",
    "subset_data_dir": "./data",
    "descriptions_file": "./descriptions.json",
    "input_size": [3, 224, 224],
    "workers": 8,
    "train_samples_per_class": 100,
    "val_samples_per_class": 40,
    "test_samples_per_class": 100,

    # -------------------------------------------------------------------------
    # Gemini
    # -------------------------------------------------------------------------
    "gemini_model": "gemini-2.5-flash-lite",
    "gemini_rpm_limit": 500,

    # -------------------------------------------------------------------------
    # Text encoder
    # -------------------------------------------------------------------------
    "text_encoder_name": "sentence-transformers/all-MiniLM-L6-v2",
    "text_embed_dim": 384,

    # -------------------------------------------------------------------------
    # Training
    # -------------------------------------------------------------------------
    "amp": True,
    "batch_size": 16,
    "channels_last": True,
    "clip_grad": 5.0,
    "clip_mode": "norm",
    "epochs": 30,
    "lr": 0.0007,
    "min_lr": 5.0e-06,
    "opt": "lamb",
    "opt_betas": [0.9, 0.999],
    "opt_eps": 1.0e-08,
    "seed": 0,
    "sched": "cosine",
    "validation_batch_size": 64,
    "warmup_epochs": 3,
    "warmup_lr": 1.0e-06,
    "weight_decay": 0.05,

    # -------------------------------------------------------------------------
    # Model
    # -------------------------------------------------------------------------
    "backbone": "nvidia/MambaVision-S-1K",
    "use_text_features": True,

    # -------------------------------------------------------------------------
    # Checkpoints
    # -------------------------------------------------------------------------
    "initial_checkpoint": "",
    "loadcheckpoint": "",
    "resume": "",

    # -------------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------------
    "output_root": "./output",
    "results_txt_name": "epoch_results.txt",
    "validate_only": False,
}
