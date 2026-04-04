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

## Step1 Parameters

Step1 没有单独的命令行参数，主要通过 `step1/generate_pass_data.py` 文件顶部的配置 dataclass 修改。

### ScenarioConfig

- `start_time_utc = 2026-03-24 08:00:00 UTC`
- `end_time_utc = 2026-03-24 08:30:00 UTC`
- `coarse_step_sec = 1.0`
- `fine_step_sec = 0.01`
- `buffer_sec = 10.0`
- `min_elevation_deg = 10.0`
- `min_pass_duration_sec = 3.0`

作用：
- 控制仿真时间范围
- 控制过境搜索粗采样和精采样步长
- 控制可见仰角门限和最短过境时长

### ReceiverConfig

- `latitude_deg = 45.772625`
- `longitude_deg = 126.682625`
- `altitude_m = 154.0`

作用：
- 设置地面接收机的地理位置

### HpopConfig

- `mass_kg = 260.0`
- `drag_area_m2 = 1.5`
- `drag_coefficient = 2.2`
- `gravity_degree = 70`
- `gravity_order = 70`
- `position_tolerance_m = 10.0`
- `min_step_sec = 1.0e-3`
- `max_step_sec = 300.0`

作用：
- 控制 HPOP 轨道传播器的动力学建模与数值积分参数

### DebugConfig

- `enable_error_analysis = True`
- `position_unit = "m"`
- `velocity_unit = "m/s"`

作用：
- 控制调试分析和输出单位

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

## Step2 Parameters

Step2 主要通过命令行参数控制，默认参数定义在 `step2/run_step2_rhodot_robust_wls.py` 中。

### Data And Window Settings

- `--data-dir`
  默认值：自动查找 `step1_data_generation/output`
  作用：指定 Step1 输出数据目录

- `--output-dir`
  默认值：`step2/output`
  作用：指定 Step2 结果输出目录

- `--orbit-source`
  默认值：`HPOP`
  可选：`HPOP` 或 `SGP4`
  作用：选择使用哪一类轨道数据

- `--use-full-pass`
  默认值：开启
  作用：使用整段过境数据

- `--windowed`
  默认值：关闭
  作用：改为只使用时间窗口内的数据

- `--start-sec`
  默认值：`0.0`
  作用：窗口起始秒

- `--duration-sec`
  默认值：`300.0`
  作用：窗口长度

- `--measurement-step-sec`
  默认值：`0.5`
  作用：观测抽样步长

### Monte Carlo Settings

- `--trial-count`
  默认值：`500`
  作用：Monte Carlo 重复次数

- `--seed`
  默认值：`20260326`
  作用：随机种子

- `--observation-sample-fraction`
  默认值：`0.20`
  作用：从全部观测池中抽取的观测比例

- `--initial-offset-km`
  默认值：`50.0`
  作用：初始位置误差大小，单位 km

### Physical And Noise Settings

- `--height-constraint-sigma-m`
  默认值：`10.0`
  作用：高度软约束标准差

- `--sigma-iri-true`
  默认值：`1.0`
  作用：IRIDIUM 伪距率观测噪声标准差

- `--sigma-orb-true`
  默认值：`2.0`
  作用：ORBCOMM 伪距率观测噪声标准差

- `--receiver-clock-drift-true-mps`
  默认值：`0.0`
  作用：真实接收机钟漂

### Robust Estimation Settings

- `--robust-scale-mps`
  默认值：`None`
  说明：若不手动指定，则默认使用 `(sigma_iri_true + sigma_orb_true) / 2`
  作用：抗差标准化尺度

- `--outlier-rates`
  默认值：`[0.02, 0.05, 0.08, 0.10]`
  作用：设置需要测试的野点比例

- `--outlier-scale-min`
  默认值：`6.0`
  作用：野点幅值下界，单位是观测标准差倍数

- `--outlier-scale-max`
  默认值：`10.0`
  作用：野点幅值上界，单位是观测标准差倍数

- `--huber-k`
  默认值：`2.5`
  作用：Huber 抗差阈值

### Solver Settings

- `--inner-max-iter`
  默认值：`30`
  作用：抗差 WLS 最大内层迭代次数

- `--position-tol-m`
  默认值：`1.0e-4`
  作用：位置收敛阈值

- `--clock-drift-tol-mps`
  默认值：`1.0e-8`
  作用：钟漂收敛阈值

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

一个更完整的示例：

```bash
python run_step2_rhodot_robust_wls.py \
  --orbit-source HPOP \
  --trial-count 100 \
  --outlier-rates 0.02 0.05 0.08 0.10 \
  --measurement-step-sec 0.5 \
  --huber-k 2.5
```

## Notes

- Step2 默认会优先查找 `step1_data_generation/output` 风格的数据目录。
- 如果数据路径不同，可以通过命令行参数 `--data-dir` 手动指定。
- Step1 的参数主要通过直接修改脚本顶部配置完成。
- Step2 的参数主要通过命令行传入，适合做批量实验和对比实验。
