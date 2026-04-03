# LEO Positioning Clean Project

本目录是整理后的最小可交付版本，只保留 `step1`、`step2` 的核心代码和各自依赖文件，适合上传到 GitHub。

## Directory Structure

```text
clean_project/
├── README.md
├── step1/
│   ├── generate_pass_data.py
│   └── requirements.txt
└── step2/
    ├── run_step2_rhodot_robust_wls.py
    ├── step2_core.py
    └── requirements.txt
```

## Step1 Function

`step1/generate_pass_data.py` 的功能是生成后续定位实验所需的 LEO 卫星过境观测基础数据。

它主要完成以下工作：

- 读取卫星轨道信息，并进行轨道传播。
- 生成接收机与卫星之间的可见过境数据。
- 输出每条过境对应的状态量数据文件，供定位算法直接调用。
- 生成过境索引和辅助图，用于检查数据质量和筛选实验对象。

Step1 的输出本质上是 Step2 的输入。  
Step2 不直接做轨道传播，而是直接读取 Step1 生成的过境数据。

## Step2 Function

`step2/run_step2_rhodot_robust_wls.py` 的功能是基于 Step1 生成的过境数据，完成静态接收机定位实验。

当前 Step2 的核心设定如下：

- 观测量使用伪距率 `rhodot`
- 求解方法使用抗差 WLS
- 抗差模型使用 Huber 权函数
- 估计参数包括接收机 ECEF 位置和接收机钟漂
- 使用高度软约束增强定位稳定性
- 支持不同野点比例下的 Monte Carlo 仿真

Step2 的结果输出重点是图片而不是表格：

- 所有野点比例叠加在一张图上的 ENU 定位散点图
- 每个野点比例对应的 `90%` 水平定位误差曲线
- `90%` 水平定位误差随野点比例变化图
- 收敛率随野点比例变化图

## Requirements

Step1 与 Step2 的依赖分别写在各自目录下：

- `step1/requirements.txt`
- `step2/requirements.txt`

建议分别安装，避免不必要的环境耦合。

## Basic Usage

### Step1

先进入 `step1`，安装依赖并生成过境数据：

```bash
cd step1
pip install -r requirements.txt
python generate_pass_data.py
```

### Step2

在 Step1 输出数据存在的前提下，进入 `step2` 运行抗差定位实验：

```bash
cd step2
pip install -r requirements.txt
python run_step2_rhodot_robust_wls.py --trial-count 20
```

## Notes

- Step2 默认会优先查找 `step1_data_generation/output` 风格的数据目录。
- 如果数据路径不同，可以通过命令行参数 `--data-dir` 手动指定。

