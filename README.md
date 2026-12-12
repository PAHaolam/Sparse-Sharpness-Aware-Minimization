# Sparse-Sharpness-Aware-Minimization

This is the official implementation of NeurIPS 2022 ["Make Sharpness-Aware Minimization Stronger: A Sparsified Perturbation Approach"](https://arxiv.org/abs/2210.05177#) (in Pytorch).  

<!-- ## Introduction -->

## Installation
- Clone this repo
```bash
git clone git@github.com:Mi-Peng/Sparse-Sharpness-Aware-Minimization.git
cd Sparse-Sharpness-Aware-Minimization
```

- Create a virtual environment (e.g. Anaconda3)
```bash
conda create -n ssam python=3.8 -y
conda activate ssam
```
- Install the necessary packages

Install Pytorch following the [official installation instructions](https://pytorch.org/get-started/locally/).
```bash
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=11.3 -c pytorch
```

Install wandb(optional)
```bash
pip install wandb
```

- Dataset preparation

We use CIFAR10, CIFAR100 and ImageNet in this repo.

For the CIFAR dataset, you don't need to do anything, pytorch will do the trivia about downloading.

For ImageNet dataset, we use standard ImageNet dataset, which could be found in  http://image-net.org/. Your ImageNet file structure should look like:
```bash
$ tree data
imagenet
├── train
│   ├── class1
│   │   ├── img1.jpeg
│   │   ├── img2.jpeg
│   │   └── ...
│   ├── class2
│   │   ├── img3.jpeg
│   │   └── ...
│   └── ...
└── val
    ├── class1
    │   ├── img4.jpeg
    │   ├── img5.jpeg
    │   └── ...
    ├── class2
    │   ├── img6.jpeg
    │   └── ...
    └── ...
```
## Config Introduction
In `configs/default_cfg.py`, we list the common args：
- `--dataset`. The dataset you used, choice: `CIFAR10_base`, `CIFAR10_cutout`, `CIFAR100_base`, `CIFAR100_cutout` and `ImageNet_base`.
- `--model`. The model you used, choice: `resnet18`, `vgg11_bn`, `wideresnet28x10`...
- `--opt`. The optimizer you used. `sgd` for SGD, `sam-sgd` for SAM (within SGD), `ssamf-sgd` for Fisher-SparseSAM (within SGD) and so on.
- `--sparsity`. The proportion of weight that does not calculate perturbation (Only works for ssamd and ssamf).
- `--update_freq`. How many epochs to update the mask (Only works for ssamd and ssamf).
- `--num_samples`. The number of samples to calculate Fisher Information (Only works for ssamf).
- `--drop_rate`. (Only works for ssamd). 
- `--drop_strategy`. choice: `weight`, `gradient`, `random` (Only works for ssamd). 
- `--growth_strategy`. choice:  `weight`, `gradient`, `random `(Only works for ssamd).
- `--wandb`. action="store_true", if you want to record the information on wandb.

## Training
Training Resnet18 on CIFAR10 with SGD.
```bash
python train.py --model resnet18 --dataset CIFAR10_cutout --datadir [Path2Data] --opt sgd --lr 0.05 --weight_decay 5e-4 --seed 1234 --wandb
```

Training WideResNet on CIFAR100 with SAM.
```bash
python train.py --model wideresnet28x10 --dataset CIFAR100_cutout --datadir [Path2Data] --opt sam-sgd --lr 0.05 --weight_decay 1e-3 --rho 0.2 --seed 1234 --wandb
```

Take ResNet18 on CIFAR10 training with Fisher-SparseSAM as an example.
```bash
python train.py --model resnet18 --dataset CIFAR10_cutout --datadir [Path2Data] --opt ssamf-sgd --rho 0.1 --weight_decay 1e-3 --sparsity 0.5 --num_samples 16 --update_freq 1 --seed 1234 --wandb
```


Training ResNet50 on ImageNet with SSAMF:
```bash
python train.py --epochs 90 --batch_size 256 --model resnet50 --dataset ImageNet_base --datadir [Path2Data] --opt ssamf-sgd --rho 0.7 --weight_decay 1e-4 --sparsity 0.5 --num_samples 128 --update_freq 1 --seed 1234
```

## Ablation Ref
1. Visualization Loss Landscape

Thanks [Visualizing the Loss Landscape of Neural Nets](https://arxiv.org/abs/1712.09913) [\[code\]](https://github.com/tomgoldstein/loss-landscape) for their work.

2. Hessian Spectra

Thanks https://github.com/amirgholami/PyHessian for their work.

`plot_hessian_spectra.py` reproduces Figure 5 of the paper (Hessian spectra of ResNet18 on CIFAR10 for SGD / SAM / SSAM). For each checkpoint it estimates the top-5 eigenvalues (power iteration), reports `lambda1` and `lambda1/lambda5`, and draws the eigenvalue density with the Lanczos algorithm (stochastic Lanczos quadrature).

```bash
python plot_hessian_spectra.py \
    --ckpt SGD=logs/<sgd_run>/checkpoint.pth \
           SAM=logs/<sam_run>/checkpoint.pth \
           SSAM=logs/<ssamd_run>/checkpoint.pth \
    --datadir [Path2Data] \
    --out figure5.pdf
```
The script prints `lambda1` and `lambda1/lambda5` for every model and saves the figure to `figure5.pdf`. A GPU is used automatically if available, otherwise it falls back to CPU (much slower).

Arguments of `plot_hessian_spectra.py`:
- `--ckpt`. One or more `NAME=path/to/checkpoint.pth` pairs (required).
- `--datadir`. Folder containing CIFAR10, the same as `--datadir` in training (required; CIFAR10 is downloaded if missing).
- `--hessian_batch_size`. Number of training samples used to compute the Hessian. Default `50`.
- `--mini_hessian_batch_size`. Samples per forward pass; must divide `--hessian_batch_size`. Lower it if you run out of GPU memory. Default `50`.
- `--lanczos_iter`. Number of Lanczos iterations. Default `100`.
- `--n_v`. Number of random starting vectors for Lanczos; larger is smoother but slower. Default `1`.
- `--seed`. Seed for the samples used to compute the Hessian. All models share the same samples. Default `1`.
- `--out`. Output figure path (`.pdf` / `.png`). Default `figure5.pdf`.


## Citation
```bash
@article{mi2022make,
  title={Make Sharpness-Aware Minimization Stronger: A Sparsified Perturbation Approach},
  author={Mi, Peng and Shen, Li and Ren, Tianhe and Zhou, Yiyi and Sun, Xiaoshuai and Ji, Rongrong and Tao, Dacheng},
  journal={arXiv preprint arXiv:2210.05177},
  year={2022}
}
```
