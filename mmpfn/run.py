"""Run Optuna tuning for the multimodal MMPFN experiments.

初学者阅读提示：
这个文件是一个“实验入口脚本”，作用不是定义模型结构，而是把下面几件事串起来：
1. 读取数据集和配置文件。
2. 用 Optuna 网格搜索 `mgm_heads` / `cap_heads` 等融合模块超参数。
3. 每组超参数下执行多次微调和测试集评估。
4. 输出当前数据集上表现最好的参数组合。
"""

from __future__ import annotations

import os 

from torch.utils.data import random_split

from mmpfn.datasets import PADUFES20Dataset, AirbnbDataset, CBISDDSMDataset, ClothDataset, PetfinderDataset, SalaryDataset

import os 
import torch 
import numpy as np 
import pandas as pd

from sklearn.metrics import accuracy_score
from mmpfn.models.mmpfn import MMPFNClassifier
from mmpfn.models.mmpfn.constants import ModelInterfaceConfig
from mmpfn.models.mmpfn.preprocessing import PreprocessorConfig
from mmpfn.scripts_finetune_mm.finetune_mmpfn_main import fine_tune_mmpfn

import optuna
import sys
import yaml
from functools import partial


def objective(trial, dataset_name="", dataset=None, train_dataset=None, test_dataset=None, features_per_group=2, mixer_type='MGM+CAP'):
    """One Optuna trial: train and evaluate one hyper-parameter combination.

    `trial` 由 Optuna 传入，里面会保存本轮要尝试的参数。
    返回值是本轮的平均 accuracy；Optuna 会最大化这个返回值。
    """
    
    # 从配置文件给出的候选列表中取一个组合，例如 mgm_heads=8、cap_heads=4。
    mgm_heads = trial.suggest_categorical("mgm_heads", mgm_heads_list)
    cap_heads = trial.suggest_categorical("cap_heads", cap_heads_list)
    
    
    print(f"mgm_heads:{mgm_heads}, cap_heads:{cap_heads}")

    # 这里假设 MGM 产生的 token 数不能少于 CAP 需要聚合的 head 数。
    # 不满足约束的组合直接给 0 分，避免浪费训练时间。
    if mgm_heads < cap_heads:
        return 0.

    accuracy_scores = []
    for seed in range(5):
        # 同一组参数跑 5 个随机种子，减少一次随机划分带来的偶然性。
        torch.manual_seed(seed)

        if dataset is not None:
            # 大多数数据集先构造成一个完整 Dataset，再在这里随机切成 8:2。
            train_len = int(len(dataset) * 0.8)
            test_len = len(dataset) - train_len
            
            train_dataset, test_dataset = random_split(dataset, [train_len, test_len])

            X_train = train_dataset.dataset.x[train_dataset.indices]
            y_train = train_dataset.dataset.y[train_dataset.indices]
            X_test = test_dataset.dataset.x[test_dataset.indices]
            y_test = test_dataset.dataset.y[test_dataset.indices]
            image_train = train_dataset.dataset.embeddings[train_dataset.indices]
            image_test = test_dataset.dataset.embeddings[test_dataset.indices]
        else:
            X_train = train_dataset.x
            y_train = train_dataset.y
            X_test = test_dataset.x
            y_test = test_dataset.y
            image_train = train_dataset.embeddings
            image_test = test_dataset.embeddings
        
        # TabPFN/MMPFN 对缺失值比较敏感；这里把每列 NaN 替换为“本列最小值 - 1”。
        # 这样模型可以把缺失值当成一个特殊但稳定的数值，而不是遇到 NaN 后传播出无效结果。
        for i in range(X_train.shape[1]):
            col = X_train[:, i]
            col[np.isnan(col)] = np.nanmin(col) - 1
        for i in range(X_test.shape[1]):
            col = X_test[:, i]
            col[np.isnan(col)] = np.nanmin(col) - 1

        torch.cuda.empty_cache()

        save_path_to_fine_tuned_model = f"./checkpoints/finetuned_mmpfn_{dataset_name}.ckpt"
        
        try:
            fine_tune_mmpfn(
                # path_to_base_model="auto",
                save_path_to_fine_tuned_model=save_path_to_fine_tuned_model,
                # Finetuning HPs
                # 这里是演示/搜索用的较短微调配置；真正训练时可以在 yaml 中加大搜索空间。
                time_limit=60,
                finetuning_config={"learning_rate": 0.00001, "batch_size": 1, "max_steps": 100},
                validation_metric="log_loss",
                # Input Data
                X_train=pd.DataFrame(X_train),
                image_train=image_train,
                y_train=pd.Series(y_train),
                categorical_features_index = list(range(0, n_cats)),
                device="cuda",  # use "cpu" if you don't have a GPU
                task_type="multiclass",
                # Optional
                show_training_curve=False,  # Shows a final report after finetuning.
                logger_level=0,  # Shows all logs, higher values shows less
                freeze_input=True,  # Freeze the input layers (encoder and y_encoder) during finetuning
                mixer_type=mixer_type, # MGM MGM+CAP MoE
                mgm_heads=mgm_heads,
                cap_heads=cap_heads,
                features_per_group=features_per_group,
            )
        except Exception as e:
            print("Fine-tuning failed with exception:", e)
            continue

        # disables preprocessing at inference time to match fine-tuning
        # 微调阶段已经把输入整理成数值特征；推理阶段关闭额外预处理，避免训练/推理分布不一致。
        no_preprocessing_inference_config = ModelInterfaceConfig(
            FINGERPRINT_FEATURE=False,
            PREPROCESS_TRANSFORMS=[PreprocessorConfig(name='none')]
        )

        # Evaluate on Test Data
        # 加载刚保存的微调权重，然后用 scikit-learn 风格的 fit/predict 做测试集预测。
        model_finetuned = MMPFNClassifier(
            model_path=save_path_to_fine_tuned_model,
            inference_config=no_preprocessing_inference_config, 
            ignore_pretraining_limits=True,
            mixer_type=mixer_type, # MGM MGM+CAP MoE
            mgm_heads=mgm_heads,
            cap_heads=cap_heads,
            features_per_group=features_per_group,
            categorical_features_indices = list(range(0, n_cats)),
        )

        clf_finetuned = model_finetuned.fit(X_train, image_train, y_train)
        acc_score = accuracy_score(y_test, clf_finetuned.predict(X_test, image_test))
        print("accuracy_score (Finetuned):", acc_score)
        accuracy_scores.append(acc_score)

    # get mean and std of accuracy scores
    mean_accuracy = np.mean(accuracy_scores)
    std_accuracy = np.std(accuracy_scores)
    print("Mean Accuracy:", mean_accuracy)
    print("Std Accuracy:", std_accuracy)
    
    return mean_accuracy


if __name__ == "__main__":
    
    # 命令行参数：第 1 个参数是数据集名；某些数据集还需要第 2 个参数指定子任务。
    if len(sys.argv) < 2:
        sys.exit(1)
    elif len(sys.argv) > 2:
        task_name = sys.argv[2]
    dataset_name = sys.argv[1]

    # 每个数据集有自己的搜索空间和融合设置，统一放在 configs/{dataset_name}.yaml。
    with open(f"configs/{dataset_name}.yaml", 'r') as f:
        config = yaml.safe_load(f)

    dataset, train_dataset, test_dataset = None, None, None
    data_path = os.path.join(os.getenv('HOME'), f"workspace/research/MultiModalPFN/mmpfn/data/{dataset_name}")
    # 不同数据集的原始字段和图像/文本特征不同，因此这里按名称实例化对应 Dataset。
    if dataset_name == "pad_ufes_20":
        dataset = PADUFES20Dataset(data_path)
        _ = dataset.get_images()
        _ = dataset.get_embeddings()
    elif dataset_name == "cbis_ddsm":
        train_dataset = CBISDDSMDataset(data_path=data_path, data_name=f'csv/{task_name}_case_description_train_set.csv', kind=task_name, image_type=config['image_type'])
        _ = train_dataset.get_images()
        _ = train_dataset.get_embeddings(mode='train')
        test_dataset = CBISDDSMDataset(data_path=data_path, data_name=f'csv/{task_name}_case_description_test_set.csv', kind=task_name, image_type=config['image_type'])
        _ = test_dataset.get_images()
        _ = test_dataset.get_embeddings(mode='test')
    elif dataset_name == "petfinder-adoption-prediction":
        dataset = PetfinderDataset(data_path)
        _ = dataset.get_images()
        _ = dataset.get_embeddings(multimodal_type=task_name) # text, image, all
    elif dataset_name == "cloth":
        dataset = ClothDataset(data_path)
        _ = dataset.get_embeddings()
    elif dataset_name == "airbnb":
        dataset = AirbnbDataset(data_path)
        _ = dataset.get_embeddings()
    elif dataset_name == "salary":
        dataset = SalaryDataset(data_path)
        _ = dataset.get_embeddings()

    if dataset is None:
        n_cats = len(train_dataset.cat_features)
    else:
        n_cats = len(dataset.cat_features)

    mgm_heads_list = config['mgm_heads_list']
    cap_heads_list = config['cap_heads_list']
    features_per_group = config['features_per_group']
    mixer_type = config.get('mixer_type', 'MGM+CAP')
    
    # GridSampler 表示穷举 yaml 中给出的所有 head 组合。
    study = optuna.create_study(
        sampler=optuna.samplers.GridSampler({
            'mgm_heads': mgm_heads_list,
            'cap_heads': cap_heads_list,
        }),
        direction="maximize",
    )
    study.optimize(
        partial(
            objective, 
            dataset_name=dataset_name, 
            dataset=dataset, 
            train_dataset=train_dataset, 
            test_dataset=test_dataset,
            features_per_group=features_per_group,
            mixer_type=mixer_type,
        ), 
        n_trials=len(mgm_heads_list) * len(cap_heads_list))

    # Print results
    print("Best parameters:", study.best_params)
    print("Best value:", study.best_value)
