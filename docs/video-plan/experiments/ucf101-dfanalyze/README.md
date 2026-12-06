# UCF101 embeddings in df-analyze

The supervisor's request: the final frozen model's embeddings, taken from DeepTune's knowledge representation layer,
analysed with [df-analyze](https://github.com/stfxecutables/df-analyze).

Recorded result (fit on the train file, scored on the split-1 test actors): logistic regression 93.0 %, kNN 91.6 %,
LightGBM 89.6 %, dummy 0.8 %, all without feature selection. Feature selection (association or prediction based)
changed accuracy by less than 0.5 points. DeepTune's own linear head on the same two frozen backbones: 92.3 %.

Steps (split 1, from the repository root):

1. Manifests: `../ucf101-data/make_ucf101_manifests.py`.
2. Features: `extract_features.py --precision bf16` for V-JEPA 2 ViT-L and SigLIP (as in `../ucf101-accuracy/run-extract.ps1`).
3. Grouped split: `scripts/study_grouper_leakage.py` (seed 0, grouped arm; command in its docstring).
4. Two probes with a 64-unit embedding layer, one per backbone:
   `python train_feature_head.py --features FEATURES --train_df train_split.parquet --val_df val_split.parquet --test_df test_split.parquet --out probe-vjepa --head linear_probe --num_classes 101 --num_epochs 20 --fixed-seed --added_layers 2 --embed_size 64 --save_embeddings`
   (the same with the SigLIP features and `--out probe-siglip`).
5. Export: `python docs/video-plan/experiments/ucf101-dfanalyze/export_embeddings.py probe-vjepa probe-siglip export`.
6. df-analyze: `./docs/video-plan/experiments/ucf101-dfanalyze/run-dfanalyze.ps1 -DfAnalyze <df-analyze clone> -Export export -Out result`
   (CPU, about 6 h).
