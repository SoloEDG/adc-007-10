# ADC-007 Pipeline Lab

两条独立但在同一页面可见的实验路径：

* TypeScript **forward-only 调度模拟**保留四阶段时间线。同虚拟设备按微批次提交顺序串行，阶段依赖限制启动时间。不是1F1B训练调度，不保证最优调度，不执行GPU。总时间和吞吐使用输入的模拟毫秒。`idleMs`为完整作业窗口减阶段忙碌时间；`tailIdleMs`为全作业结束减该阶段最后结束。激活数值为假设估计，不是实际驻留峰值。
* Python标准库 **CPU真实数值训练**：8维输入、12维tanh隐藏层、标量线性输出、均方损失与一次同步SGD。每个微批次真实前向/反向，所有微批次使用同一版本参数，以实际全局样本数归一；最后才更新参数。含唯一sample ID、原序输出、完整梯度、更新参数、末批分组。原 `train_step` 是顺序执行，不提供通信、检查点迁移、GPU或跨步异步训练。
* 新增独立的 **两阶段交错数值训练入口** `native/pipeline.py`：阶段0和阶段1按微批交错执行真实前向/反向，最多两个微批的激活在途，所有事件标记同一参数版本；全部反向贡献完成后只更新一次。返回事件轨迹、样本输出、全量梯度和更新参数。执行仍是单进程CPU事件顺序，不是物理并行或跨训练步异步更新；它与前向耗时模拟互不驱动。
* 新增 **样本级早退训练入口** `native/early_exit.py`：在两阶段模型上为每个样本增加 stage-0 早退头。样本完成 stage-0 后按自身结果二选一——达到可接受结果即早退，唯一最终输出来自早退头，只做早退头与 stage-0 反向、永不进入 stage-1；否则继续到 stage-1 全头并完成两段反向。每个输入只有一个最终输出（按原序返回），所有样本冻结在同一参数版本、按全局样本数归一累加到同一梯度账本、最后只更新一次；删除早退样本会直接造成已执行阶段的梯度缺项，本实现不删样本，故不缺项。退出策略支持显式 `ID->bool` 映射、按种子洗牌的 `ratio_decisions`（任意比例，含非整除尾批）与按样本自身残差的 `threshold_policy`。

### 早退链路如何与逐样本参考核对

`native/early_exit.py` 同时提供纯函数 `schedule_early_exit`（不含任何梯度运算）和独立逐样本参考 `reference_early_exit_step`（每样本单独走它实际执行的阶段，标量输出/损失，梯度按列用 `math.fsum` 归约）。内核与参考从相同微批划分和退出决策各自派生同一套逻辑虚拟刻度（四台串行设备 f0/f1/b1/b0，每个操作占一个递增刻度），因此可逐样本核对完成顺序、起止刻度、单样本延迟、makespan 与在途资源。调度复用 `pipeline.py` 的交错窗口：微批 `c` 的 stage-0 前向必须等微批 `c-2` 排空，故在途微批恒 ≤2、在途样本 ≤2×微批大小，内核在每块反向排空后即释放其激活。刻度是逻辑事件时钟，不是墙钟，也不宣称物理并行。

基准 `native/early_exit_benchmark.py` 分别观察 **全部早退、无人早退、部分早退** 三个场景，逐场景记录墙钟与 `tracemalloc` 峰值、对独立参考的输出/梯度/参数误差、逐样本时钟一致性，并做两项额外审计：(1) 用「仅早退」「仅继续」两个独立子集分别反算梯度，验证两者之和逐参数等于完整账本（`gradient_ledger_gap` 为 0 即无缺项），且早退样本对其已执行 stage-0/早退头的贡献非零、两条路径的梯度互不串扰；(2) 在途上限与「每输入一个输出」不变量。早退跳过 stage-1，故全早退的逻辑 makespan 不大于无人早退。

## 运行

环境：Python 3.9+（无需numpy/GPU）；Node 22+。本次验证环境见生成JSON。

```sh
npm ci
npm run test:native
npm run benchmark
npm run benchmark:pipeline
npm run benchmark:early-exit
npm run dev
npm run typecheck
npm test
npm run build
```

`npm run benchmark`更新`public/training-benchmark.json`；开发页面刷新或重新构建后展示它，包括真实输出与梯度。页面调度控件仅改变模拟，不会重新执行Python。页面会明确报告JSON读取失败。文件含源代码SHA256和环境，修改内核后须重新生成；静态网页没有Python执行服务。

`npm run benchmark:pipeline`更新`public/pipeline-benchmark.json`，独立记录交错数值执行和原同步训练在同一输入上的重复墙钟、分轮`tracemalloc`分配峰值，以及对独立整批参考的输出、梯度、参数误差。事件记录含微批编号、阶段、前反向和参数版本。页面另有只读卡片展示这份命令快照；模拟控件不会重新执行数值训练。`tracemalloc`不是进程RSS或显存；该入口不能证明跨设备吞吐。

`npm run benchmark:early-exit`更新`public/early-exit-benchmark.json`，在同一固定输入上分别给出全部早退、无人早退、部分早退三个场景的墙钟、`tracemalloc`峰值、对逐样本参考的最大绝对误差、逻辑 makespan/完成顺序/在途峰值，以及梯度账本缺口和早退子集 stage-0 梯度证据。页面第三张只读卡片展示该快照；模拟控件不会重新执行数值训练。命令行可改样本数与微批（含非整除尾批）：

```sh
python3 native/early_exit_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-early-exit.json
```

独立整批标量参考使用独立前向循环、按列归约梯度；测试还用中心差分检查每个参数梯度。正常、非整除尾批、单样本、不同微批大小、重复ID、非法维度/非有限输入、样本重排和20步更新均覆盖。有限输入仍可能导致算术溢出；原生内核检测非有限输出/梯度/更新并拒绝返回，基准禁止写入NaN/Infinity。模拟时间或派生指标超出浮点表示范围也明确拒绝。新增可手算的tanh(0)梯度与全局均值归一化测试。基准最大绝对误差门槛1e-12适用于内置小规模float64负载；不宣称普遍数值误差保证。

```sh
python3 native/benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-large.json
python3 native/pipeline_benchmark.py --samples 1025 --microbatch 64 --repeat 7 --output /tmp/adc007-pipeline-large.json
```

每轮从相同参数重做一个训练步；预热一次，墙钟`perf_counter_ns`重复7次并保留原值。另做7次`tracemalloc`测内核新增Python分配峰值，不把内存跟踪开销混入墙钟。该值包含返回输出/梯度/参数与sample ID分组，不含预先生成的输入、初始参数、解释器及进程RSS。它不是显存，也不能代表仅激活内存。固定种子保证数据一致，不保证不同机器墙钟一致；基准不是GPU性能。所有候选题仍须逐题建立真实预算和独立P5/P6验收。

## 提示词文档

项目根目录已有[10 条 0-1 与 5 条 Feature 提示词文档](adc-007_提示词_1209.md)，采用可直接使用的标准题面版式。验收状态、预算与 P5/P6 证据单独记录在项目外审计。
