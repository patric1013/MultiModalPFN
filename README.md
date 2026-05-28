# Multi-Modal PFN (Prior-data Fitted Network)

![Crates.io](https://img.shields.io/crates/l/Ap?color=orange)
![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen)
![CVPR 2026](https://img.shields.io/badge/CVPR-2026-blue)

## Latest News
**MMPFN Paper Accepted to CVPR 2026** Our work on Multi-Modal Prior-data Fitted Networks has been accepted for presentation at CVPR 2026. Check back for the camera-ready version and supplementary materials. 

## Introduction 
> **MMPFN** is an extension of **TabPFN**, designed to handle **multimodal data** — combining tabular, image, and text inputs in a unified learning framework. While TabPFN has shown strong performance on purely tabular datasets, it lacks the ability to integrate heterogeneous modalities.
>
> Comprehensive experiments on datasets show that MMPFN **outperforms state-of-the-art baselines**, efficiently leveraging diverse data types to enhance predictive performance. This demonstrates the potential of extending **prior-data fitted networks** into the multimodal domain, offering a scalable and effective solution for heterogeneous data learning.

## Set-up

Conda Environment
```
conda env create -f environment.yaml
```

Install
```
python setup.py develop
```

Place the checkpoint file and dataset in their respective locations, then update the model_path as shown below:

```
ln -s /path/to/model/params # symlink parameter
ln -s /path/to/data # symlink data

model_path = Path(__file__).parent/ "parameters" / "tabpfn-v2-classifier.ckpt"
```

## Usage


To reproduce the experimental results, you can run `run_pad_ufes_20_mmpfn.py`, which uses Optuna to explore all hyperparameters.  
```
python run_pad_ufes_20_mmpfn.py
```

To view the results obtained with the optimized parameters, open and execute the notebook file `run_pad_ufes_20_mmpfn.ipynb`.

## 中文代码阅读导航

如果你是初学者，建议按下面顺序阅读已经补充中文注释的核心文件：

1. `mmpfn/run.py`: 实验入口，负责读取数据集配置、调用 Optuna 搜索超参数、执行微调和测试。
2. `mmpfn/datasets/*.py`: 各数据集适配器，负责把原始 csv、图片或文本整理成 `x`、`embeddings`、`y`。
3. `mmpfn/scripts_finetune_mm/finetune_mmpfn_main.py`: 多模态微调主循环，包含加载模型、构造验证集、训练 step、保存最优 checkpoint。
4. `mmpfn/scripts_finetune_mm/training_utils/*.py`: 训练辅助逻辑，包括 DataLoader、validation、loss 和 early stopping。
5. `mmpfn/models/mmpfn/classifier.py` 与 `regressor.py`: sklearn 风格的高层接口，负责 `fit()` / `predict()` 的输入校验、预处理和推理引擎创建。
6. `mmpfn/models/mmpfn/inference.py`: 推理执行策略，解释不同 `fit_mode` 下缓存什么、预测时怎么 forward。
7. `mmpfn/models/mmpfn/model/transformer.py`: 底层 Transformer 和多模态融合模块，重点看 `MultiheadGatedMLP`、`CrossAttentionPooler`、`MoE`、`token_append()`。


## License
This project follows the original TabPFN license policy(Apache 2.0 with additional attribution requirement): [here](https://priorlabs.ai/tabpfn-license/)
