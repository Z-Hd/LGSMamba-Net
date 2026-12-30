# LGSMamba-Net

3D medical image segmentation with local feature extraction, Haar wavelet downsampling and clustering-enhanced tri-oriented Mamba.

## Implementation map

| Component | Source |
| --- | --- |
| Network, encoder and decoder | [LGSMambaNet](model/lgsmambanet.py) |
| GMRFC local feature block | `GSC` in the encoder, retaining the historical checkpoint names |
| 3D-HWD | [HWD3D](model/HWD3d_enhance.py) |
| CCM3 and tri-oriented scanning | `MambaLayer` and [the bundled v3cc implementation](mamba/mamba_ssm/modules/mamba_simple.py) |
| VerSe2019 configuration and split checks | [verse.py](verse.py) |

The current scripts cover VerSe2019. AMOS-MR and WORD-CT use separate 7:2:1 protocols. Their experiment launchers, original case lists and trained weights are unavailable in this checkout. The CIFAR and BraTS examples in `legacy/` are unrelated to these three evaluations.

## Vertebral CT weights

[Download best_model_0.8810.pt (244 MB)](https://github.com/Z-Hd/LGSMamba-Net/releases/download/vertebra-26class-v1/best_model_0.8810.pt) | [Release notes](https://github.com/Z-Hd/LGSMamba-Net/releases/tag/vertebra-26class-v1)

SHA-256 `e8c61fbec171df0f960329cdbba3dc8586a92ccfc7f95cd4a8ec896bd57a708f`

This archived checkpoint has 26 outputs including background. Its inference settings use K=4 and stage windows [8, 8, 4, 4]. The paper reference uses K=2 and [8, 4, 2, 2]. The exact training run has not been verified. The number in the filename should not be interpreted as a test score.

Use the scripts on [the paper code branch](https://github.com/Z-Hd/LGSMamba-Net/tree/codex/paper-code-cleanup). After setting up the environment, paired images, labels and split manifest described below, save the downloaded file in the repository root and run:

```bash
echo "e8c61fbec171df0f960329cdbba3dc8586a92ccfc7f95cd4a8ec896bd57a708f  best_model_0.8810.pt" | sha256sum -c -
python 2_preprocessing_verse.py --archived-vertebra
python 4_predict.py --archived-vertebra --data_dir data/fullres/vertebra26 --split data/verse-split.json --checkpoint best_model_0.8810.pt
```

The flag selects fixed CT intensity statistics during preprocessing and a 128 x 128 x 128 inference window with the archived clustering settings during prediction. This code path has not been validated end to end on GPU. For research use only.

## Environment

Use Linux with CUDA-enabled PyTorch, a matching CUDA toolkit and a C++ compiler. Run from the repository root so Python finds the bundled MONAI and training code. The following is a starting environment, without a verified version lock. Build the local extensions to include the custom Mamba code.

```bash
python -m pip install setuptools wheel packaging ninja einops transformers tensorboard batchgenerators SimpleITK MedPy pandas scipy scikit-image scikit-learn tqdm "numpy<2"
CAUSAL_CONV1D_FORCE_BUILD=TRUE python -m pip install --no-build-isolation ./causal-conv1d
MAMBA_FORCE_BUILD=TRUE python -m pip install --no-build-isolation ./mamba
python -c "import verse; model = verse.build_model(); print(type(model).__name__)"
```

## VerSe2019

1. Place paired CT images and masks with identical filenames such as `case001.nii.gz` under `data/raw_data/Verse2019/imagesTr/` and `labelsTr/`. Use unique stems without extra dots. The scripts expect background 0 and foreground labels 1 through 25. Verify the mapping before training.
2. Preprocess to 1 mm isotropic spacing. Each case needs an NPZ and a PKL file in `data/fullres/train/`.
3. Supply `data/verse-split.json` using the original case IDs without extensions. The manuscript reserves the last quarter in official order for testing and divides the remainder 4:1 for training and validation. The example below illustrates the file format only. No partition is randomly regenerated.
4. Train with 112 x 160 x 128 crops. Select a validation checkpoint explicitly. Prediction retains the original 64 x 160 x 224 sliding window, Gaussian blending, 50% overlap and three-axis mirroring.

```json
{"train": ["case001", "case002"], "val": ["case003"], "test": ["case004"]}
```

```bash
python 2_preprocessing_verse.py
python 3_train.py --split data/verse-split.json
# Replace the example filename with the selected checkpoint.
python 4_predict.py --split data/verse-split.json --checkpoint logs/verse/model/best_model_0.0000.pt
python 5_compute_metrics_from_preds.py --split data/verse-split.json
```

Use a clean prediction directory for each run. Check the inference log for skipped cases. With `--split`, evaluation checks the filenames in `prediction_results/verse/` against the test list and stops on missing ground truth or unreadable pairs. Dice and HD95 CSVs go to `prediction_results/result_metrics/`.

Training and prediction share a 26-channel output head. Clustering parameters are registered before optimizer creation and strict checkpoint loading. Older checkpoints missing these parameters or using a different head require the original matching model configuration.

Run `python -m unittest test_verse` for the split checks without PyTorch or patient data.
