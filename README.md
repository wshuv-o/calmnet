# CALM-Net

## Adaptive tangent-space features for cross-session EEG movement-intent decoding under temporally structured test streams

## Network architecture

![Network architecture](assets/network_architecture.png)

A multi-scale log-power stem is augmented with an adaptive tangent-space branch. Each window's
shrinkage-regularised covariance is mapped to the tangent space at a running reference **M**,
which is updated from incoming EEG without labels, also at test time. The branch is useful
when the reference memory μ (batch size N divided by update rate m) is longer than the
stream's median single-class block τ<sub>blk</sub>; when it is shorter, the reference follows
the class instead of the session drift and accuracy drops (cohort B).

## Requirements

Python 3.10+ and `pip install -r requirements.txt` (PyTorch, MNE, braindecode, moabb).

## Datasets

| Cohort | Dataset | Task | n |
|---|---|---|---|
| A | [OpenNeuro ds007788](https://openneuro.org/datasets/ds007788) | exoskeleton walking vs standing, sessions weeks apart | 7 |
| B | MoBI treadmill BCI, Luu et al. ([doi](https://doi.org/10.1038/s41598-017-09187-0)) | treadmill walking vs standing | 8 |
| C | [PhysioNet EEGMMIDB](https://physionet.org/content/eegmmidb/1.0.0/) | motor execution vs rest | 20 |
| D | BCI Competition IV-2a / BNCI2014-001 ([doi](https://doi.org/10.3389/fnins.2012.00055)) | left vs right hand imagery, two days | 9 |
| E | DECODED, EUROBENCH ([doi](https://doi.org/10.1038/s41597-023-02243-7)) | exoskeleton walking with motor imagery vs standing | 7 |

Place the data under `datasets/` (or set `CALMNET_DATA`):

```
datasets/ds007788/              BIDS dataset
datasets/mobi_treadmill/        SL01-T01/ ... (eeg.txt, joints.txt, conductor.txt)
datasets/eegbci/MNE-eegbci-data/files/eegmmidb/1.0.0/   (mne.datasets.eegbci)
datasets/decoded/dataset.zip    (or set DECODED_ZIP)
```

Cohort D is downloaded by moabb into `MNE_DATA`.

## Usage

```bash
# stem and stem + branch, three seeds
python train.py --config config/cohortA.yaml

# fully causal processing (forward-only filters, causal reference update)
python train.py --config config/cohortC.yaml --causal-filter --causal-update

# reference memory mu = N / m, here N = 4, m = 1 (mu = 4 windows)
python train.py --config config/cohortC.yaml --arms stem_tangent --batch 4 --momentum 1.0

# a published decoder in the same pipeline
python train.py --config config/cohortD.yaml --arms bd:EEGNeX

# every experiment in the paper
bash scripts/run_all.sh

# statistics, cost and figures from the stored results (no training)
python -m analysis.stats
python -m analysis.cost
python make_figures.py
```

Each run writes `results/<out>.json` (cohort means and per-participant values) and, per
participant and seed, `model.pth`, the training curve, the confusion matrix and the test
metrics under `results/runs/`.

## Results

![Results across five cohorts](assets/table_five_cohorts.png)

![Comparison with published decoders](assets/table_published_decoders.png)

The running reference on the covariance cone. On cohort A (18-window class blocks) it stays
in one place as the classes alternate; on cohort B (214-window blocks) it moves to whichever
class is streaming:

![Reference path on the SPD cone](assets/fig_cone.png)

What the running reference removes: on cohort A the session drift (SD 0.29 to 0.10) while
the Walk-Stop contrast is kept (0.37); on cohort B much of the contrast as well (0.36 to 0.20):

![Reference maps](assets/fig_refmaps.png)

## BibTEX
```
@article{10.1088/1741-2552/aecafb,
	author={Abha, Esm E Moula Chowdhury and Suva, Md Wahiduzzaman and Islam, Md Tauhidul and Sajin, Md. Imtiaj Alam and Chayon, Hasibur Rashid},
	title={Adaptive tangent-space features for cross-session EEG movement-intent decoding under temporally structured test streams},
	journal={Journal of Neural Engineering},
	url={http://iopscience.iop.org/article/10.1088/1741-2552/aecafb},
	year={2026},
	abstract={Objective. Cross-session changes in Electroencephalography (EEG) spatial statistics can degrade movement-intent decoding and motivate repeated recalibration. We ask whether explicit covariance features improve cross-session decoding when their reference is updated during inference, and how that adaptation should relate to the stream's temporal structure.&#xD;&#xD;Approach. A log-power convolutional decoder is augmented with an adaptive tangent-space branch: each window's shrinkage-regularized covariance is mapped to the tangent space at a running reference estimated from incoming EEG without test labels, then fused with the convolutional embedding. We characterize adaptation by the reference memory µ relative to the median single-class block duration τblk. We evaluate five cohorts (51 participants, three data-split seeds) against the stem alone and eight published neural decoders trained using the same pipeline, with causal processing.&#xD;&#xD;Main results. Under fully causal processing, the branch raised balanced accuracy by 0.048 on a motor-execution cohort held out from model development, by 0.042 on a motor-imagery cohort recorded on two days, and by 0.036 and 0.010 on two exoskeleton cohorts, and raised the threshold-independent area under the ROC curve on the first two. On the fifth cohort, the only one whose median class block outlasted the estimator memory, accuracy fell by 0.170. Within the held-out cohort, a memory below its five-window block reversed the effect (+0.076 to −0.077) when each batch entered its own reference, and mapping each batch before it entered the reference turned −0.080 into +0.069. In 34 of 35 configurations, the sign followed how far the reference's class composition moved with the class.&#xD;&#xD;Significance. Adaptive covariance features improve cross-session EEG decoding when the running reference averages over task states. The estimator memory, the class-block duration and the update order determine whether it does, and all three are known from the fitting recordings, so the operating regime can be checked before deployment.}
}
```
## License

MIT
