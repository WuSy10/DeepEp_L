# Kernel Trace 通信日志

Kernel Trace 是 DeepEP 的通信 kernel 日志采集功能，适用于 Ascend950 Global Clos 环境中 V1 `Buffer` 和 V2 `ElasticBuffer` 的 eager UDMA 路径。采集以单个 rank 上的一次 kernel 启动为单位，覆盖该路径中受支持的 Notify、Dispatch 和 Combine kernel。日志包含 kernel 类型、参与 AIV 数和输入规模等运行信息，以及 Host 侧的提交时间。完成记录还给出 kernel 在 NPU 上的起止时间和耗时，便于按通信组和 rank 追踪各通信阶段的执行情况。

## 启用与验证

采集默认关闭，在启动业务前设置下面的变量，使同一 EP 组内所有 rank 在创建 Buffer 前都继承该设置。关闭采集时，将变量设为 `0` 或取消设置，再重启任务。

```bash
export DEEPEP_TRACE_RECORDER_ENABLE=1
```

| 可选环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `DEEPEP_TRACE_DIR` | `/dockerdata/.trmt/deepep/` | 本机日志目录。采集器会自动创建目录，运行进程需要写权限。 |
| `DEEPEP_TRACE_POLL_INTERVAL_MS` | `2` ms | 后台线程每轮扫描前的等待时间。 |
| `DEEPEP_TRACE_TIMEOUT_MS` | `10000` ms | 从 kernel 启动封装正常返回起，等待完成信号的超时阈值。 |

### 单机四卡验证

在已安装支持 Kernel Trace 的 DeepEP wheel 的环境中，从仓库根目录运行。

```bash
export DEEPEP_TRACE_RECORDER_ENABLE=1

python -u benchmarks/clos/bench_v2_bandwidth.py \
  --ep-size 4 --nnodes 1 --aiv 32 --dtypes bf16 --expand 0 \
  --num-tokens 2048 --hidden 6144 --num-topk 8 --experts-per-rank 32 \
  --warmup 2 --iterations 5 --no-flush-l2-cache \
  --output "./bandwidth_trace_$(date +%Y%m%d_%H%M%S)"
```

运行结束后，在日志目录的非空文件中查看本次运行的记录。`--output` 是带宽测试结果的目录。测试 V1 时，将脚本名换成 `bench_v1_bandwidth.py`，使用新的输出目录。

## 日志解读

文件名为 `trmt-deepep-trace-<commId>-<busId>-<序号>.txt`，内容是 UTF-8 JSONL，每行一个 JSON 对象。`commId` 是通信组 ID，`busId` 是本机的 CANN 物理设备编号。

### 完成与超时

| `type` | 含义 |
| --- | --- |
| `2` | 所有参与 AIV 的完成序号已收齐，记录包含设备起止时间和耗时。 |
| `1` | 后台扫描时已到超时阈值，完成序号仍未收齐。`start_time`、`end_time`、`elapsed_ns`、`start_tick` 和 `end_tick` 均为 `null`。 |

一次 kernel 启动最多写一条超时记录。采集器会继续等，同一次启动后来完成时，用同一个 `gid` 补写 `type=2`。查找时在同一主机、通信组、设备和进程的日志中匹配 `gid`。

下面是一条 Dispatch 通信完成记录。`op=2` 表示 Dispatch 通信，设备执行区间约为 536.15 µs。

```jsonl
{"type":2,"gid":41,"op":2,"op_count":6,"dispatch_count":6,"ep_size":4,"bus_id":3,"rank":0,"hidden_size":6144,"num_experts":128,"num_sms":32,"num_tokens":2048,"topk":8,"pid":4126,"stream":187651428151400,"comm_id":2717172868911859237,"launch_time":"2026-12-03 08:59:59.990000","start_time":"2026-12-03 08:59:59.990100","end_time":"2026-12-03 08:59:59.990636","elapsed_ns":536148,"start_tick":157389176335094,"end_tick":157389176871242}
```

### 字段说明

| 字段 | 含义 |
| --- | --- |
| `comm_id` / `rank` / `bus_id` / `pid` / `stream` | 通信组 ID / 组内 rank / CANN 物理设备编号 / Host 进程号 / 本地 ACL 流句柄。 |
| `type` / `gid` / `op` / `op_count` | 事件类型 / 进程内 kernel 启动序号，从 1 开始 / kernel 编号 / 本 rank 在当前通信组内同类 kernel 的启动计数，从 0 开始。 |
| `dispatch_count` | 本 rank 的 Python Dispatch 调用计数，从 0 开始，fresh 和 cached 各计一次。同一次 Dispatch 的 Notify 和通信 kernel 共享此值。Combine 沿用 handle 关联的原始 fresh Dispatch 计数，缺失时为 `null`。 |
| `launch_time` / `start_time` / `end_time` | Host 提交前的墙钟 / 设备最早开始和最晚结束的参考墙钟。时间显示为 UTC+8。 |
| `elapsed_ns` / `start_tick` / `end_tick` | 设备执行耗时（ns） / 参与 AIV 中最早的开始 tick / 最晚的结束 tick。 |
| `num_sms` | 本次实际参与的 AIV 数。 |
| `ep_size` / `hidden_size` / `num_experts` / `num_tokens` / `topk` | EP 组大小 / 输入特征维度 / EP 组专家总数 / 本 rank 的原始 Dispatch 输入 token 数 / 每个 token 的 top-k 专家槽位数。 |

短格式（`op=0,1,3,6`）有 17 个字段。长格式有 22 个字段，增加上表最后一行的 5 项。缺失的元数据字段值为 `null`。

### Kernel 编号

| `op` | Kernel | 阶段 |
| --- | --- | --- |
| 0 | `notify_dispatch_kernel` | fresh Dispatch 的计数和通知 |
| 1 | `cached_notify_dispatch_kernel` | cached Dispatch 的通知同步 |
| 2 | `direct_dispatch_udma_kernel` | Dispatch 通信 |
| 3 | `cached_notify_combine_kernel` | 独立 Combine Notify |
| 4 | `direct_combine_udma_kernel` | Combine 通信和归约融合 |
| 5 | `direct_combine_udma_comm_kernel` | Combine 独立通信 |
| 6 | `direct_combine_udma_reduce_kernel` | Combine 独立归约 |
| 7 | `direct_combine_udma_early_kernel` | Combine 提前发送 |
| 8 | `direct_combine_udma_remaining_kernel` | Combine 剩余阶段 |
| 9 | `direct_combine_udma_pipeline_kernel` | Combine 流水阶段 |

每个实际启动的 kernel 独立记录。以 V1 为例，fresh Dispatch 通常有 `op=0` 和 `op=2`，cached Dispatch 有 `op=1` 和 `op=2`。只有执行路径启动独立 Combine Notify 时，才会看到 `op=3`。

### 文件轮转与留存

每个通信组、每张物理设备使用 0–7 共 8 个轮转文件，每个文件上限为 1 GB（十进制）。下一条日志放不下时，采集器切换到下一个文件并清空该文件的旧内容。

设备锁用于避免多个进程同时操作同一目录内同一设备的日志。采集器下次启动时会根据归属标记清理该目录内属于这张设备的旧日志，需要留存的文件请在重跑前移出日志目录。

## 采集原理

| 阶段 | 发生了什么 |
| --- | --- |
| Host 提交 | C++ 为本次 kernel 预留采集槽，分配启动序号并记录提交前的时间。启动封装正常返回后，槽位进入待采集状态。 |
| NPU 执行 | 各参与 AIV 记录自己的起止 tick，再把本次启动序号写入 `done_seq`。 |
| 后台写入 | 同一 Host 进程中的后台线程扫描槽位。所有参与 AIV 的 `done_seq` 都匹配本次启动序号后，C++ 汇总时间并批量编码 JSONL，Python 将数据写到轮转文件。 |

槽位可以循环使用，新的启动序号用来识别本轮数据，避免把槽位上次使用时留下的 tick 当成本次结果。

设备耗时取参与 AIV 中最晚的结束 tick 减去最早的开始 tick。Ascend950 的设备计数器为 1 GHz，每 tick 对应 1 ns。首次创建采集器时，短校准 kernel 采样设备 tick，Host 用提交前和同步后的时间估计采样时刻，再换算到系统墙钟。换算误差可能使 `start_time` 早于 `launch_time`，读设备耗时直接用 `elapsed_ns`。

正常退出时，采集器会尽量写出已完成的记录。Trace 自身关闭时和原生析构中的设备同步各设 2 秒超时。关闭同步失败后，仍会尝试补扫并关闭日志文件。

## 监测开销验收

以单机四卡为例，脚本使用相同输入，交替运行 Trace 关闭（OFF）和开启（ON）两种模式，对比 API 耗时，并校验业务输出和日志。每次运行需指定一个新的输出目录。

```bash
python -u tests/runtime/test_kernel_trace.py --npu --api-version v2 \
  --ep-size 4 --first-device 0 \
  --num-tokens 2048 --hidden 6144 --num-topk 8 --experts-per-rank 32 \
  --aiv 32 --pairs 6 --windows 3 --iterations 100 --warmup 10 \
  --output "./kernel_trace_acceptance_$(date +%Y%m%d_%H%M%S)"
```

测试 V1 时将 `--api-version` 改为 `v1`。多机测试时，为每台主机填写对应的 `--node-rank`，各节点统一设置 `--nnodes`、`--master-addr`（节点 0 的可达地址）、`--run-id` 和测试参数。汇总在节点 0 的 `node0/acceptance.json`。

精度检查和预热结束后，脚本分窗口执行 fresh Dispatch、cached Dispatch、无权重 Combine 和带权重 Combine。窗口末尾的设备同步计入耗时。每个窗口取最慢 rank 的每次 API 耗时，每次试验取各窗口的中位数。每对的开销按 `(ON 耗时 / OFF 耗时 - 1) × 100%` 计算。打开 `acceptance.json`，查看每项操作的开销中位数、95% 区间和判定。每对试验的原始耗时在 `runs.json`，运行配置在 `config.json`。`pairXX_on/trace/` 保存开启采集时生成的日志。
