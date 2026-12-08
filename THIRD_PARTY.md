# Attribution and scope

The MIT grant in [LICENSE](LICENSE) applies to original PRISM contributions. The source tree also incorporates work from the following projects. Retain their notices when redistributing a permitted component.

| Component | Upstream and terms |
|---|---|
| Geometric transformer, registration utilities | [GeoTransformer](https://github.com/qinzheng93/GeoTransformer), [MIT notice](licenses/GeoTransformer.txt) |
| Vector-neuron layers | [Vector Neurons](https://github.com/FlyingGiraffe/vnn), [MIT notice](licenses/VectorNeurons.txt) |
| Position-aware convolutions and equivariant backbone | [PAConv](https://github.com/CVMI-Lab/PAConv), [Apache 2.0](licenses/PAConv.txt), and [PARENet](https://github.com/yaorz97/PARENet) |
| Prompt attention | [Bag-of-Queries](https://github.com/amaralibey/Bag-of-Queries), [MIT notice](licenses/Bag-of-Queries.txt) |
| Grid subsampling and cloud geometry | [KPConv-PyTorch](https://github.com/HuguesTHOMAS/KPConv-PyTorch), [MIT notice](licenses/KPConv.txt) |
| Weighted Procrustes | The source credits [PointDSC](https://github.com/XuyangBai/PointDSC). |
| GPU nearest neighbor kernels | The bundled KNN-CUDA 0.2 kernel credits Vincent Garcia and collaborators and adaptations by Christopher B. Choy. The original kernel carries attribution, noncommercial and share-alike terms. [Upstream kNN-CUDA](https://github.com/vincentfpgarcia/kNN-CUDA) · [upstream notice](licenses/kNN-CUDA.txt) |

Code adapted from PARENet, PointDSC, pointops and the KNN wrapper is credited to its original authors and remains subject to their terms.

## Data and weights

KITTI Odometry is supplied by the Karlsruhe Institute of Technology and the Toyota Technological Institute at Chicago under CC BY-NC-SA 3.0. The example scan pair in `examples/kitti_pair/` is derived from KITTI. nuScenes is distributed by its creators under its dataset terms. The PRISM checkpoints are distributed through Hugging Face, and their terms are stated on the model card. [KITTI dataset terms and citation](https://www.cvlibs.net/datasets/kitti/) · [nuScenes terms](https://www.nuscenes.org/terms-of-use)
