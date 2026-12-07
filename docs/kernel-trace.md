# DeepEP 通信日志

| 功能 | 记录内容 | 默认开关 |
| --- | --- | --- |
| [Kernel Trace](#kernel-trace) | 记录每次通信 kernel 的 Host 提交时间、NPU 执行时间和超时事件 | `DEEPEP_TRACE_RECORDER_ENABLE=0` |
| [Python API 统计](#python-api-统计) | 按进程汇总 API 调用次数和平均 Host 耗时 | `TRMT_LOG_ENABLE=true` |

两套采集可以在同一个进程内同时运行，各自使用独立的开关和输出文件。

## Kernel Trace

Kernel Trace 是 DeepEP 的通信 kernel 日志采集功能，适用于 Ascend950 Global Clos 环境中 V1 `Buffer` 和 V2 `ElasticBuffer` 的 eager UDMA 路径。采集以单个 rank 上的一次 kernel 启动为单位，覆盖该路径中受支持的 Notify、Dispatch 和 Combine kernel。日志包含 kernel 类型、参与 AIV 数和输入规模等运行信息，以及 Host 侧的提交时间。完成记录还给出 kernel 在 NPU 上的起止时间和耗时，便于按通信组和 rank 追踪各通信阶段的执行情况。

### 启用与验证

采集默认关闭，在启动业务前设置下面的变量，使同一 EP 组内所有 rank 在创建 Buffer 前都继承该设置。关闭采集时，将变量设为 `0` 或取消设置，再重启任务。

```bash
export DEEPEP_TRACE_RECORDER_ENABLE=1
```

| 可选环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `DEEPEP_TRACE_DIR` | `/dockerdata/.trmt/deepep/` | 本机日志目录。采集器会自动创建目录，运行进程需要写权限。 |
| `DEEPEP_TRACE_POLL_INTERVAL_MS` | `2` ms | 后台线程每轮扫描前的等待时间。 |
| `DEEPEP_TRACE_TIMEOUT_MS` | `10000` ms | 从 kernel 启动封装正常返回起，等待完成信号的超时阈值。 |

#### 单机四卡验证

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

### 日志解读

文件名为 `trmt-deepep-trace-<commId>-<busId>-<序号>.txt`，内容是 UTF-8 JSONL，每行一个 JSON 对象。`commId` 是通信组 ID，`busId` 是本机的 CANN 物理设备编号。

#### 完成与超时

| `type` | 含义 |
| --- | --- |
| `2` | 所有参与 AIV 的完成序号已收齐，记录包含设备起止时间和耗时。 |
| `1` | 已超时，且至少有一个参与 AIV 已开始执行。`start_tick` 取本次扫描确认的 AIV 中最早的开始 tick，`start_time` 为对应墙钟。`end_time`、`end_tick` 和 `elapsed_ns` 为 `null`。 |
| `3` | 已超时，Host 的启动封装已正常返回，后台尚未确认任何参与 AIV 已开始执行。所有设备时间字段为 `null`。 |

后台只有在达到超时阈值且尚未收齐完成序号时才检查开始序号。一次 kernel 启动最多写一条 `type=1` 或 `type=3`，采集器会继续等待完成。同一次启动后来完成时，用同一个 `gid` 补写 `type=2`，此时的 `start_tick` 取所有参与 AIV 中最早的值。查找时在同一主机、通信组、设备和进程的日志中匹配 `gid`。

下面是一条 Dispatch 通信完成记录。`op=2` 表示 Dispatch 通信，设备执行区间约为 536.15 µs。

```jsonl
{"type":2,"gid":41,"op":2,"op_count":6,"dispatch_count":6,"ep_size":4,"bus_id":3,"rank":0,"hidden_size":6144,"num_experts":128,"num_sms":32,"num_tokens":2048,"topk":8,"pid":4126,"stream":187651428151400,"comm_id":2717172868911859237,"launch_time":"2026-12-03 08:59:59.990000","start_time":"2026-12-03 08:59:59.990100","end_time":"2026-12-03 08:59:59.990636","elapsed_ns":536148,"start_tick":157389176335094,"end_tick":157389176871242}
```

#### 字段说明

| 字段 | 含义 |
| --- | --- |
| `comm_id` / `rank` / `bus_id` / `pid` / `stream` | 通信组 ID / 组内 rank / CANN 物理设备编号 / Host 进程号 / 本地 ACL 流句柄。 |
| `type` / `gid` / `op` / `op_count` | 事件类型 / 进程内 kernel 启动序号，从 1 开始 / kernel 编号 / 本 rank 在当前通信组内同类 kernel 的启动计数，从 0 开始。 |
| `dispatch_count` | 本 rank 的 Python Dispatch 调用计数，从 0 开始，fresh 和 cached 各计一次。同一次 Dispatch 的 Notify 和通信 kernel 共享此值。Combine 沿用 handle 关联的原始 fresh Dispatch 计数，缺失时为 `null`。 |
| `launch_time` / `start_time` / `end_time` | Host 提交前的墙钟 / 设备最早开始和最晚结束的参考墙钟。时间显示为 UTC+8。 |
| `elapsed_ns` / `start_tick` / `end_tick` | 设备执行耗时（ns） / 已确认开始的参与 AIV 中最早的开始 tick / 参与 AIV 中最晚的结束 tick。 |
| `num_sms` | 本次实际参与的 AIV 数。 |
| `ep_size` / `hidden_size` / `num_experts` / `num_tokens` / `topk` | EP 组大小 / 输入特征维度 / EP 组专家总数 / 本 rank 的原始 Dispatch 输入 token 数 / 每个 token 的 top-k 专家槽位数。 |

短格式（`op=0,1,3,6`）有 17 个字段。长格式有 22 个字段，增加上表最后一行的 5 项。缺失的元数据字段值为 `null`。

#### Kernel 编号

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

#### 文件轮转与留存

每个通信组、每张物理设备使用 0–7 共 8 个轮转文件，每个文件上限为 1 GB（十进制）。下一条日志放不下时，采集器切换到下一个文件并清空该文件的旧内容。

设备锁用于避免多个进程同时操作同一目录内同一设备的日志。采集器下次启动时会根据归属标记清理该目录内属于这张设备的旧日志，需要留存的文件请在重跑前移出日志目录。

### 监测开销验收

以单机四卡为例，脚本使用相同输入，交替运行 Trace 关闭（OFF）和开启（ON）两种模式，对比 API 耗时，并校验业务输出和日志。示例关闭 Python API 统计以单独测量 Kernel Trace 的开销。每次运行需指定一个新的输出目录。

```bash
TRMT_LOG_ENABLE=false python -u tests/runtime/test_kernel_trace.py --npu --api-version v2 \
  --ep-size 4 --first-device 0 \
  --num-tokens 2048 --hidden 6144 --num-topk 8 --experts-per-rank 32 \
  --aiv 32 --pairs 6 --windows 3 --iterations 100 --warmup 10 \
  --output "./kernel_trace_acceptance_$(date +%Y%m%d_%H%M%S)"
```

测试 V1 时将 `--api-version` 改为 `v1`。多机测试时，为每台主机填写对应的 `--node-rank`，各节点统一设置 `--nnodes`、`--master-addr`（节点 0 的可达地址）、`--run-id` 和测试参数。汇总在节点 0 的 `node0/acceptance.json`。

精度检查和预热结束后，脚本分窗口执行 fresh Dispatch、cached Dispatch、无权重 Combine 和带权重 Combine。窗口末尾的设备同步计入耗时。每个窗口取最慢 rank 的每次 API 耗时，每次试验取各窗口的中位数。每对的开销按 `(ON 耗时 / OFF 耗时 - 1) × 100%` 计算。打开 `acceptance.json`，查看每项操作的开销中位数、95% 区间和判定。每对试验的原始耗时在 `runs.json`，运行配置在 `config.json`。`pairXX_on/trace/` 保存开启采集时生成的日志。

## Python API 统计

覆盖 Direct 后端的 V1 `Buffer` 和 V2 `ElasticBuffer`，以及 Mesh+Clos 后端的 V2 `ElasticBuffer`。统计的是 Python 发起的 native 调用，耗时从调用开始算到该接口在 Host 上返回。

| 后端 | 统计项 |
| --- | --- |
| Direct V1/V2 | `get_dispatch_layout`、`intranode_dispatch`、`intranode_combine` |
| Mesh+Clos V2 | `internode_dispatch`、`internode_combine`、`low_latency_dispatch`、`low_latency_combine` |

Direct V2 的 `intranode_combine` 耗时对应 native 提交入口 `_intranode_combine_begin`。

### API 统计配置

在创建 Buffer 前设置环境变量。每个进程在首次成功创建受支持的 Buffer 时初始化统计。

| 环境变量 | 默认值 | 作用 |
| --- | --- | --- |
| `TRMT_LOG_ENABLE` | `true` | 设为 `false` 可关闭统计。 |
| `TRMT_LOG_PATH` | `/dockerdata/.trmt/log` | API 统计日志目录。 |
| `TRMT_LOG_INTERVAL` | `60` | 汇总写入周期，单位为秒，最小值为 `1`。 |
| `TRMT_LOG_CONSOLE_OUTPUT` | `false` | 设为 `true` 时也把统计输出到 stdout。 |

### API 统计输出

统计写入 `<TRMT_LOG_PATH>/buffer.log`，每行依次是汇总时间、API 名称、调用次数和平均 Host 耗时（ns）。

```text
2026-12-05 17:30:00.123, intranode_dispatch, 100, 42500
```

例如，`100` 表示该进程在本统计周期内有 100 次该接口调用正常返回，`42500` 是这 100 次调用的平均 Host 耗时。Device 上异步执行的 kernel 起止时间可从 Kernel Trace 查到。

`buffer.log` 的轮转阈值为 100 MiB，最多保留 5 份编号备份。后台线程启动时尝试向日志目录上一级的 `deepep.config.json` 追加一条 JSONL，记录 `deepep_version` 和 `timestamp`。锁被占用或写入失败时跳过这条版本记录，API 调用统计继续运行。

业务线程把样本追加到容量为 100000 的队列。队列满时丢弃新样本。单个后台线程每秒汇总一次，按配置周期写盘。获取日志文件锁最多等待 5 秒，锁超时或日志写入失败时停用 API 统计。

正常退出时尝试写出剩余记录，最多等待后台线程 1 秒。文件 I/O 卡住或进程被强制终止时，尚未写出的记录可能丢失。
