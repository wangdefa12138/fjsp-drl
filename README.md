# fjsp-drl
Implementation of the IEEE TII paper [Flexible Job Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning](https://ieeexplore.ieee.org/document/9826438). *IEEE Transactions on Industrial Informatics*, 2022.

```
@ARTICLE{9826438,  
   author={Song, Wen and Chen, Xinyang and Li, Qiqiang and Cao, Zhiguang},  
   journal={IEEE Transactions on Industrial Informatics},   
   title={Flexible Job Shop Scheduling via Graph Neural Network and Deep Reinforcement Learning},   
   year={2023},  
   volume={19},  
   number={2},  
   pages={1600-1610},  
   doi={10.1109/TII.2022.3189725}
 }
```

## 快速开始

### 环境安装

* python $\ge$ 3.6.13
* pytorch $\ge$ 1.8.1
* numpy $\ge$ 1.19.5
* pandas $\ge$ 1.1.5
* openpyxl $\ge$ 3.0.0
* matplotlib $\ge$ 3.3.0

安装核心依赖：

```
pip install -r requirements.txt
```

如果需要 Visdom 可视化或 CUDA 显存监控，可以额外安装可选依赖：

```
pip install -r requirements-optional.txt
```

```visdom``` 只在 ```config.json``` 中 ```train_paras.viz``` 设为 ```true``` 时需要。```nvidia-ml-py``` 提供可选的 ```pynvml``` 模块，```test.py``` 会在 CUDA 机器上用它检测显存占用，并在显存占用过高时清理缓存的环境对象。CPU 运行不需要该依赖。

### 项目结构

```
fjsp-drl/
|-- config.json              # 实验、模型、训练和测试参数配置
|-- train.py                 # 训练入口
|-- test.py                  # 测试入口
|-- validate.py              # 训练过程中调用的验证工具
|-- PPO_model.py             # PPO 策略网络、价值网络、经验缓存和更新逻辑
|-- mlp.py                   # MLP 模块，参考 L2D 实现
|-- data_dev/                # 验证集实例，按问题规模划分
|-- data_test/               # 测试集和公开 benchmark 实例，按规模/来源划分
|-- env/
|   |-- fjsp_env.py          # FJSP 调度环境和状态转移逻辑
|   |-- load_data.py         # FJSP 实例文件解析器
|   `-- case_generator.py    # 随机训练实例生成器
|-- graph/
|   `-- hgnn.py              # 异构图神经网络层
|-- model/                   # test.py 读取的待测试模型 checkpoint
|-- results/                 # 原始/参考训练好的 checkpoint
|-- save/                    # 训练曲线、测试表格和新保存的 checkpoint
`-- utils/
    |-- create_ins.py        # 生成随机 FJSP 实例
    |-- my_utils.py          # JSON 读写辅助函数
    `-- gpu_mem_track.py     # 可选的 GPU 显存跟踪工具
```

常规复现流程是：先修改 ```config.json```，运行 ```python train.py``` 训练并验证模型；选出 checkpoint 后复制到 ```model/``` 目录，再运行 ```python test.py``` 在配置好的测试集上评估。

## 复现论文结果

论文中包含多组实验，单次运行难以覆盖全部设置。因此，每次训练或测试前需要根据目标实验修改 ```config.json```。

注意：```schedule()``` 中的 ```validate_gantt()``` 用于检查调度解是否可行。正式大规模测试时，如果已经确认代码稳定，可以关闭该检查以提高运行效率。

### 训练

```
python train.py
```

运行训练前，需要确保 ```./data_dev``` 中存在与当前 ```config.json``` 问题规模对应的验证集。

### 测试

```
python test.py
```
运行测试前，需要确保 ```./model``` 中存在待测试的模型文件（```*.pt```）。

## 参考项目

* https://github.com/zcaicaros/L2D
* https://github.com/yd-kwon/MatNet
* https://github.com/dmlc/dgl/tree/master/examples/pytorch/han

