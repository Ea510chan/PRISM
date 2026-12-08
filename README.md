<h1 align="center"><img src="assets/images/prism.png" alt="" width="60" height="60" align="absmiddle"> PRISM</h1>

<p align="center">
  <strong>Prompt-Queried Rotation-Equivariant Representations<br>for Outdoor Point Cloud Registration under Large Rotations</strong>
</p>

<p align="center"><em>AAAI 2027</em></p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=iI1UIl8AAAAJ">Guohao Peng</a><sup>1∗</sup> ·
  <a href="https://scholar.google.com/citations?user=bB8c5TMAAAAJ">Yichen Zhou</a><sup>1∗†</sup> ·
  <a href="https://scholar.google.com/citations?user=p-xZwusAAAAJ">Heshan Li</a><sup>1</sup> ·
  <a href="https://github.com/GPPPPP">Zhipeng Gu</a><sup>1</sup> ·
  <a href="https://scholar.google.com/citations?user=AMqRaH4AAAAJ">Yanpu Yun</a><sup>1</sup><br>
  <a href="https://wangyuanzhe90.github.io/">Yuanzhe Wang</a><sup>2</sup> ·
  <a href="https://yfyue-bit.github.io/">Yufeng Yue</a><sup>3</sup> ·
  <a href="https://scholar.google.com/citations?user=NZNN3WIAAAAJ&amp;hl=en">Danwei Wang</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Nanyang Technological University · <sup>2</sup> Shandong University · <sup>3</sup> Beijing Institute of Technology<br>
  <sub>∗ Equal contribution · † <a href="mailto:yichen003@e.ntu.edu.sg">Corresponding author</a></sub>
</p>

<p align="center">
  <a href="https://ea510chan.github.io/PRISM/"><img src="assets/badges/project-page.svg" alt="Project Page"></a>
  <a href="https://huggingface.co/Eachan/PRISM"><img src="assets/badges/weights.svg" alt="Weights on Hugging Face"></a>
  <a href="https://huggingface.co/datasets/Eachan/PRISM-datasets"><img src="assets/badges/datasets.svg" alt="Datasets on Hugging Face"></a>
  <a href="https://arxiv.org/abs/2612.11085"><img src="assets/badges/arxiv.svg" alt="arXiv 2612.11085"></a>
  <img src="assets/badges/paper.svg" alt="Paper (coming soon)">
</p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#data-and-weights">Data and weights</a> ·
  <a href="#training-and-testing">Training and testing</a> ·
  <a href="#citation">Citation</a>
</p>

> **TL;DR**
>
> PRISM enables robust outdoor point cloud registration under large rotations: it uses learnable prompts to capture salient patch geometry, generates multi-scale pose hypotheses, and reconstructs super-resolution correspondences for precise alignment.

## Method

![PRISM pipeline from source and reference scans to the refined pose](assets/images/method.png)

PRISM estimates the rigid transform that maps the source scan into the reference frame in three steps.

| Module | Role in registration |
| --- | --- |
| **Prompt-Queried Aggregation** (PQA) | Uses learnable prompts to capture informative geometry within each patch. |
| **Multi-Scale Hypothesis Proposer** (MHP) | Generates candidate poses at the global, patch, and point levels. |
| **Super-Resolution Refinement** (SRR) | Recovers sub-voxel correspondences to refine the final pose. |

[Model implementation](prism/models/registration.py) · [Method on the project page](https://ea510chan.github.io/PRISM/#method)

## News

**2026-12-08** · 🚀 Code and [demo](#quick-start) released. Try registering your own scans in the browser!

**2026-12-07** · 📄 Our [paper](https://arxiv.org/abs/2612.11085) is on arXiv. Check it out!

**2026-12-07** · 🤗 [Weights](https://huggingface.co/Eachan/PRISM) and [datasets](https://huggingface.co/datasets/Eachan/PRISM-datasets) are on Hugging Face.

**2026-12-02** · 🎉 Our paper was accepted at **AAAI 2027**！

## Results

Registration recall (RR) is the percentage of scan pairs whose rotation and translation errors both fall below the thresholds. Same-dataset tests use the model trained on the corresponding dataset. Cross-dataset tests apply the nuScenes model to the KITTI splits and the KITTI model to the nuScenes splits, without fine-tuning.

| Test benchmark | Pairs | Same-dataset RR<br>5° / 2 m | Same-dataset RR<br>1° / 10 cm | Cross-dataset RR<br>1° / 10 cm |
|---|---:|---:|---:|---:|
| KITTI | 555 | 99.82% | 94.95% | 92.61% |
| LaRotKITTI | 836 | 94.14% | 80.38% | 77.27% |
| nuScenes | 1,412 | 100.00% | 95.61% | 91.64% |
| LaRotNuScenes | 740 | 100.00% | 94.05% | 91.89% |

LaRotKITTI and LaRotNuScenes are test-only splits with large rotations. Relative rotation exceeds 30° in 100% of LaRotKITTI pairs and 99.1% of LaRotNuScenes pairs, compared with 5.6% on KITTI and 1.8% on nuScenes.

[Results on the project page](https://ea510chan.github.io/PRISM/#results) · [Interactive comparison with UMERegRobust, DFAT and PARE-Net](https://ea510chan.github.io/PRISM/#registration-viewer)

## Installation

```bash
conda create -n prism python=3.8
conda activate prism

# PyTorch and PyTorch3D built for CUDA 11.7
pip install torch==1.13.1+cu117 --extra-index-url https://download.pytorch.org/whl/cu117
pip install pytorch3d==0.7.3 -f https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py38_cu117_pyt1131/download.html

# Other dependencies, including the Hugging Face CLI for the downloads
pip install -r requirements.txt

# Build the C++/CUDA extensions
pip install -e . --no-build-isolation
```

Tested with Ubuntu 22.04, GCC 11.4, Python 3.8, PyTorch 1.13.1, PyTorch3D 0.7.3 and CUDA 11.7 on an NVIDIA RTX 4090. A CUDA GPU is required.

## Quick start

Register two scans in your browser. After installation and with the [pretrained weights](#data-and-weights) in `weights/`, start the demo page.

```bash
python examples/demo.py
```

1. Upload a **source** and a **reference** scan: XYZ coordinates in metres as `.npy` (N × 3), KITTI `.bin`, `.ply`, `.pcd` or `.xyz`.
2. Optionally upload a **ground-truth pose**, a 4 × 4 source-to-reference matrix as `.txt` or `.npy`, to show the ground-truth alignment and the registration errors.
3. Choose the KITTI or nuScenes model and select **Register**.

![Demo page showing the input scans, the ground-truth alignment and the PRISM alignment](assets/images/demo.webp)

The page shows the scans before and after registration in synchronized 3D views, and you can download the estimated transform as `transform.json`. Scans are voxelized at the benchmark voxel size of 0.3 m unless you set the voxel size to 0.

> [!TIP]
> No dataset needed: upload the KITTI sequence 08 pair in [`examples/kitti_pair/`](examples/kitti_pair). `source.npy` is frame 000000, `reference.npy` is frame 000014 and `ground_truth.txt` is their pose. With the KITTI model, PRISM aligns them with a rotation error of 0.09° and a translation error of 0.066 m.

On a remote server, run `python examples/demo.py --host 0.0.0.0 --no-browser` and open the printed address on port 8000, or forward the port over SSH. The page loads three.js from a CDN, so the browser needs internet access.

## Data and weights

The pretrained weights and the processed datasets are hosted on Hugging Face. Download both into the repository root and verify the scans.

```bash
hf download Eachan/PRISM kitti.pth.tar nuscenes.pth.tar --local-dir weights
hf download Eachan/PRISM-datasets --repo-type dataset --local-dir data
sha256sum --quiet -c data/SHA256SUMS
```

[Weights](https://huggingface.co/Eachan/PRISM) · [Datasets](https://huggingface.co/datasets/Eachan/PRISM-datasets)

### Pretrained weights

Testing and the demo pick the checkpoint in `weights/` for the requested dataset automatically. The weights are released under CC BY-NC 4.0 for non-commercial use.

| Checkpoint | Trained on | Epoch | Test benchmarks |
|---|---|---:|---|
| `weights/kitti.pth.tar` | KITTI | 41 | KITTI, LaRotKITTI |
| `weights/nuscenes.pth.tar` | nuScenes | 83 | nuScenes, LaRotNuScenes |

### Datasets

The download places the pair lists under `metadata/` and the processed XYZ scans under `downsampled/`. The pair lists are also included in this repository. The datasets are derived from KITTI Odometry and nuScenes and released under CC BY-NC-SA 4.0 for non-commercial use.

```text
data/
├── kitti/
│   ├── metadata/                   train.pkl · val.pkl · KITTI.pkl · LaRotKITTI.pkl
│   └── downsampled/<sequence>/<frame>.npy
└── nuscenes/
    ├── metadata/                   train.pkl · val.pkl · nuScenes.pkl · LaRotNuScenes.pkl
    └── downsampled/<split>/<log>/<frame>.npy
```

| Dataset | Training pairs | Validation pairs | Test benchmarks (pairs) |
|---|---:|---:|---|
| KITTI Odometry | 1,358 | 180 | KITTI (555), LaRotKITTI (836) |
| nuScenes | 5,965 | 1,336 | nuScenes (1,412), LaRotNuScenes (740) |

Each pair list is a Python list of dictionaries with three fields: `pcd0`, the reference scan path; `pcd1`, the source scan path; and `transform`, the 4 × 4 ground-truth pose that maps the source into the reference frame. Each scan is an N × 3 float32 array of XYZ coordinates in metres, voxelized at 0.3 m.

## Training and testing

All commands run from the repository root. Each run writes to a new directory named after the benchmark and start time.

### Train

Training starts from random initialization with batch size 1 and validates after every epoch. KITTI trains through epoch 41 and nuScenes through epoch 83. [KITTI configuration](configs/train/kitti.json) · [nuScenes configuration](configs/train/nuscenes.json)

```bash
python scripts/run.py train --benchmark KITTI
python scripts/run.py train --benchmark nuScenes
```

To resume, pass `--snapshot outputs/training/<run>/snapshot.pth.tar`. For a short check of training and validation, add `--limit 1 --workers 0 --epochs 1`.

### Test

Run the pretrained models on all four test benchmarks.

```bash
for split in KITTI LaRotKITTI nuScenes LaRotNuScenes; do
  python scripts/run.py test --benchmark "$split"
done
```

To test a checkpoint from training, add `--weights outputs/training/<run>/epoch-<n>.pth.tar`. To score saved predictions again, run `python scripts/run.py eval --benchmark <benchmark> --output-dir outputs/evaluation/<run>`.

### Options

| Option | Use |
|---|---|
| `--data-root PATH` | Dataset root containing `kitti/` and `nuscenes/`, if not `data/` |
| `--output-dir PATH` | Run directory to use instead of the dated default; required by `eval` |
| `--weights PATH` | Checkpoint to test, or to initialize training from |
| `--snapshot PATH` | Training snapshot to resume, with optimizer and scheduler state |
| `--epochs N` | Train N more epochs instead of stopping at the configured epoch |
| `--limit N` | Use only the first N pairs of each split |
| `--workers N` | Number of data loader workers |

### Outputs

```text
outputs/
├── training/KITTI-20261207-133012/
│   ├── run.json            # configuration, environment and checksums of code, data and weights
│   ├── training.jsonl      # one line per epoch: learning rate, training and validation means
│   ├── epoch-<n>.pth.tar   # model checkpoint after each epoch, in the released format
│   └── snapshot.pth.tar    # latest epoch with optimizer and scheduler state, for resuming
└── evaluation/LaRotKITTI-20261207-140501/
    ├── run.json
    ├── predictions.npz     # estimated 4 × 4 pose for each pair, in pair-list order
    └── metrics.json        # registration recall and mean rotation (°) and translation (m) errors
```

## Acknowledgments

We thank the PARE-Net authors for the open-source implementation that PRISM builds on and the UMERegRobust team for the project page template. PRISM also builds on GeoTransformer for geometric attention and registration utilities. The third-party notices credit the other upstream components and describe their terms.

[PARE-Net](https://github.com/yaorz97/PARENet) · [UMERegRobust](https://yuvalh9.github.io/UMERegRobust/) · [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) · [Third-party notices](THIRD_PARTY.md) · [License](LICENSE)

## Citation

If you use PRISM in your research, please cite our AAAI 2027 paper. [Download BibTeX](CITATION.bib)

```bibtex
@inproceedings{peng2027prism,
  title     = {{PRISM}: Prompt-Queried Rotation-Equivariant Representations for Outdoor Point Cloud Registration under Large Rotations},
  author    = {Guohao Peng and Yichen Zhou and Heshan Li and Zhipeng Gu and Yanpu Yun and Yuanzhe Wang and Yufeng Yue and Danwei Wang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
