# Self-supervised AutoFlow RAFT fine-tuning on DICOM cines

This repository fine-tunes torchvision RAFT on unlabeled multi-frame DICOM videos with the Self-supervised AutoFlow recipe from Huang et al., CVPR 2023. Training needs no optical-flow labels. Inference still takes two frames.

The official AutoFlow renderer and search stack are TensorFlow 1.x / unreleased Google infrastructure. This project reimplements the paper pipeline at Colab scale: sequential search on one GPU, short inner-loop training, and Drive-safe checkpoints.

## What is implemented

1. **Search.** A layered AutoFlow renderer synthesizes labeled pairs from cine-frame textures. Candidate rendering hyperparameters are scored by the Self-AutoFlow metric on unlabeled cine pairs: photometric census loss, edge-aware smoothness, and teacher-student distillation. The top-3 configs are mixed equally.
2. **Pretrain.** RAFT is trained with the supervised sequence L1 loss on the mixed rendered dataset, starting from torchvision weights.
3. **SSL fine-tune.** The pretrained model is adapted to the cine domain with SMURF-style self-supervision: sequence loss, full-image warping, census photometric loss, occlusion masking, edge-aware smoothness, and crop distillation.
4. **Multi-frame.** For each triplet `(t-1, t, t+1)`, a tiny inversion net fuses backward and forward flow in occluded pixels. RAFT is then retrained on the fused pseudo-labels.

The default backbone is `raft_small` so a Colab GPU can run the full pipeline. Pass `--model raft_large` on a larger GPU.

## Data layout

Point `--dicom_dir` at a folder of multi-frame cine DICOMs. Subfolders are searched recursively. Each usable file must contain at least two frames for search/SSL and three frames for the multi-frame stage. Single-frame files and 3D volumes are skipped.

```text
dicoms/
  study_001.dcm
  nested/study_002.dcm
```

## Local setup

```bash
python -m pip install -r requirements.txt
```

Compressed DICOM cines need the JPEG plugins listed in `requirements.txt`.

## Train

```bash
python train_autoflow.py \
  --dicom_dir /path/to/dicoms \
  --output_dir ./outputs \
  --stage all \
  --model raft_small \
  --crop_h 256 --crop_w 320 \
  --search_iters 2 \
  --search_candidates 4 \
  --search_train_steps 150 \
  --pretrain_steps 1500 \
  --ssl_steps 2000 \
  --multiframe_steps 1000
```

Useful flags:

| Flag | Role |
| --- | --- |
| `--stage search`, `pretrain`, `ssl`, `labels`, `multiframe` | Run one part of the pipeline |
| `--resume ./outputs --auto_resume` | Continue after a Colab disconnect |
| `--max_triplets 32` | Cap the expensive per-triplet labeling step |
| `--tiny_steps 400` | Tiny-net iterations per triplet. The paper uses 2000 |
| `--synthetic_clips 4 --max_steps 2` | Smoke-test without DICOMs |
| `--model raft_large` | Larger RAFT backbone |
| `--smooth_weight 0.6 --distill_weight 4.0` | Self-AutoFlow Sintel/DAVIS metric weights |

Checkpoints are written to `output_dir/search/`, `output_dir/pretrain_final.pt`, `output_dir/ssl_final.pt`, `output_dir/labels/`, and `output_dir/autoflow_raft_final.pt`.

## Inference

```bash
python infer_autoflow.py \
  --dicom_path /path/to/clip.dcm \
  --checkpoint ./outputs/autoflow_raft_final.pt \
  --output_dir ./infer_outputs
```

## Google Colab

1. Upload this folder, or clone it, into Colab.
2. Open [`autoflow_colab.ipynb`](autoflow_colab.ipynb).
3. Enable a GPU runtime.
4. Mount Drive if the DICOMs or outputs live there.
5. Set `DICOM_DIR` and `OUTPUT_DIR`, then run the notebook.

Colab already includes CUDA PyTorch. The notebook installs `pydicom`, JPEG plugins, `tqdm`, and `matplotlib`. Keep `--batch_size 1` and start with `raft_small`. Save `OUTPUT_DIR` on Drive so checkpoints survive a session timeout.

## Smoke test

```bash
python train_autoflow.py --synthetic_clips 2 --output_dir ./smoke_outputs --stage all --max_steps 2 --search_iters 1 --search_candidates 2 --search_eval_pairs 2 --tiny_steps 5 --max_triplets 2 --num_iters 2 --crop_h 128 --crop_w 128 --max_side 160
```

## Notes

- Pretrained torchvision RAFT uses BatchNorm in the context encoder. Those statistics stay frozen during fine-tuning so the loaded weights remain valid.
- Hue and saturation augmentation default to off because cine frames are often grayscale.
- Vertical flips default to off to preserve anatomy. Horizontal flips stay on.
- Search uses only the final RAFT flow, matching the paper. SSL and multi-frame training use all intermediate RAFT flows.
- Multi-frame labeling retrains a tiny net for every triplet and is the slowest step. Cache files in `output_dir/labels/` are reused on resume.
- This is a Colab-scale replica. It does not match the paper's 96-GPU search or 3.2M-step pretrain. Increase `--search_train_steps`, `--search_candidates`, and later stage steps when a stronger GPU is available.

## Citation

```bibtex
@inproceedings{huang2023self,
  title={Self-supervised AutoFlow},
  author={Huang, Hsin-Ping and Herrmann, Charles and Hur, Junhwa and Lu, Erika
          and Sargent, Kyle and Stone, Austin and Yang, Ming-Hsuan and Sun, Deqing},
  booktitle={CVPR},
  year={2023}
}

@inproceedings{sun2021autoflow,
  title={AutoFlow: Learning a Better Training Set for Optical Flow},
  author={Sun, Deqing and Vlasic, Daniel and Herrmann, Charles and Jampani, Varun
          and Krainin, Michael and Chang, Huiwen and Zabih, Ramin and Freeman, William T. and Liu, Ce},
  booktitle={CVPR},
  year={2021}
}
```
