# Causal Temporal Convolutional Reconstruction and Residual Classification of Reduced-Lead ECGs

Code and results for the manuscript by **Aditya Rangari** (Indian Institute of Information Technology Bhopal) and **Arpan Wanve** (Revor, Nagpur).

## Summary

We reconstruct missing chest leads from the six limb leads plus a kept chest-lead subset using a compact causal temporal convolutional network (TCN, about 213k parameters), assemble a 12-lead ECG, and classify diagnostic superclasses (5), form statements (19) and rhythm statements (12) with a ResNet1D classifier (about 16M parameters).

Three training strategies were compared on PTB-XL fold 10 (n = 2,198):

- **A, separate unchanged:** standalone TCN reconstructions passed through the unchanged 12-lead classifier.
- **B, separate fine-tuned:** classifier copy fine-tuned on frozen standalone reconstructions (folds 7-8, early stopping on fold 9).
- **C, joint:** TCN and classifier trained end-to-end, warm-started from the standalone models.

Average macro AUC (A/B/C) was 0.881/0.890/0.895, 0.881/0.895/0.881 and 0.887/0.901/0.900 in the V2/V4/V5, V1/V3/V4/V5 and V1/V3/V6 kept-chest configurations, versus 0.885 with recorded 12-lead ECGs. Classifier fine-tuning on frozen reconstructions improved on the unchanged classifier in all configurations. Joint training showed no consistent advantage over fine-tuning. Joint reconstruction mean R² was 0.888-0.898 versus 0.853-0.858 for our CNN-LSTM reimplementation following Rajotte et al.; external reconstruction R² reached 0.875 on 2,000 Chapman-Shaoxing records.

Reconstructed leads are a classification-supporting input, not a clinical replacement for recorded leads. R-peak amplitude variance shrank in reconstructed leads, consistent with regression-to-the-mean effects reported for limited-lead reconstruction.

## Datasets

- PTB-XL: https://physionet.org/content/ptb-xl/ (Wagner et al., Scientific Data 2020)
- PTB Diagnostic ECG Database: https://physionet.org/content/ptbdb/
- Chapman-Shaoxing 12-lead ECG Database: https://doi.org/10.6084/m9.figshare.c.4560497.v2 (Zheng et al., Scientific Data 2020)

Data are not redistributed here. Download them from the sources above under their licences.

## Repository layout

- `src/ecg_pipeline.py` - main TensorFlow/Keras pipeline: data loading, TCN reconstructor, ResNet1D classifier, joint model, evaluation, GradCAM, gradient saliency.
- `src/baseline.py` - CNN / CNN-LSTM baseline reimplementation following Rajotte et al.
- `experiments/strengthening.py` - bootstrap confidence intervals, per-class metrics, calibration, subgroups, amplitude/ST-proxy errors, robustness stress tests, ablations.
- `experiments/joint_vs_separate.py` - controlled A/B/C comparison with paired bootstrap.
- `experiments/second_seed_4lead.py` - second-seed (123) 4-lead joint vs fine-tuned check.
- `notebooks/` - single-file Kaggle notebooks embedding the code above, in run order.
- `results/` - result JSON files and LaTeX tables from the 24 December 2026 Kaggle runs.
- `figures/` - manuscript figures.

## Running on Kaggle (free GPU)

1. Create a Kaggle notebook and import `notebooks/01-main-pipeline-kaggle.ipynb`.
2. Attach the PTB-XL/PTB dataset and the Chapman-Shaoxing dataset as inputs.
3. Select GPU T4 x2 and Save & Run All. The full retrain took about 6 h 19 min.
4. Run notebooks 02 and 03 with the main run output attached as input (weights and signal cache are discovered under `/kaggle/input`).

Trained weights and signal caches are not included in this repository.

## Local setup

```bash
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended for training; evaluation code paths also run on CPU for small checks.

## Citation

Manuscript under preparation for the Journal of Electrocardiology. Citation details will be added after publication. Please cite the datasets above when using them.

## Licence

MIT. See `LICENSE`.
