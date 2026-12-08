# KV Cache 离线Nan值检查设计

**功能定位**：Worker 在 Store 初始化之后导出一份 KV 布局 JSON。事后用这份 JSON 检查已经归档的 Posix 原始 Dump，找出含 NaN、Inf 或长度不符的记录，并定位到层、组件和文件偏移。检查不参与 load，也不改变线上 lookup。

**实现状态**：

- [PR #1702](https://github.com/ModelEngine-Group/unified-cache-management/pull/1702) 已实现 `UCMFAWAConnector` 的导出，以及只用 Python 标准库的逐元素检查。
- 本文是该能力的目标设计。JSON 契约保持不变；检查改为 NumPy 向量扫描；Direct/Layerwise 和 HLA 复用同一套 region 切分。

一条 Posix 归档文件就是一条记录。坏块指这条记录里、JSON 已经描述的字节不满足下面第 3 节的判定。

---

## 1. 两条链路

导出在服务启动时做一次。检查在 Dump 写完之后，在任意有这份 JSON 和 Dump 目录的机器上做。

```mermaid
flowchart LR
  subgraph online [Worker 启动一次]
    reg[KV cache 注册完成]
    store[创建 Store]
    export[按 tensor_size_list 写出 JSON]
    reg --> store --> export
  end
  subgraph offline [事后检查]
    json[布局 JSON]
    dump[已归档 Dump]
    plan[编译扫描计划]
    scan[按区间查 NaN 和 Inf]
    json --> plan --> scan
    dump --> scan
  end
  export --> json
```

检查器只认 JSON。Connector 只负责把「文件里每段字节从哪来、多长、是什么 dtype」写进同一份 schema。`schema_version = 1`。

```mermaid
sequenceDiagram
  autonumber
  participant W as Worker
  participant S as Store
  participant F as 元数据目录
  participant C as 离线检查器

  Note over W: register_kv_caches 先建好 layout
  W->>S: create_connector
  W->>F: 原子写入 kv-cache-主机-PID-connector.json
  Note over C: Dump 已完成，.tmp 已变成正式文件
  C->>F: 读取 JSON
  C->>C: 校验 segment 并编译扫描计划
  C->>C: 递归扫描 storage_backends
```

导出由环境变量 `UCM_KV_CACHE_METADATA_DIR` 打开。只在 worker 上执行。未设置变量时不导出。写出失败只打 warning，推理继续启动。JSON 先写入同目录临时文件，再原子替换。Scheduler 没有 KV tensor，不导出。

导出点必须在 `kv_caches` 和 layout 已经建好之后。FAWA 的 `register_kv_caches` 先填 `group_layouts`，再调用 `_create_store`，满足这个顺序。

---

## 2. 一条记录的字节布局

Store 的 `tensor_size_list` 决定 segment 的顺序和长度。检查器不再从 shape 反推文件格式。

```text
record_size_bytes
┌──────────────────────────────── payload_size_bytes ────────────────────────────────┐┌─ 文件尾 padding ─┐
│ segment 0                          │ segment 1                    │ segment 2      ││                  │
│ ┌─ region BF16 ─┐┌─ padding ─┐     │ ┌ INT8 ┐┌ FP16 scale ┐        │ ┌─ opaque ─┐  ││                  │
│ │ 可查 NaN/Inf  ││ 视图之外  │     │ │ 跳过 ││ 可查       │        │ │ 未解码   │  ││                  │
│ └───────────────┘└───────────┘     │ └──────┘└────────────┘        │ └──────────┘  ││                  │
└────────────────────────────────────────────────────────────────────────────────────┘└──────────────────┘
```

- **segment**：一次写入文件的连续字节，与 `tensor_size_list` 的一项对应。segment 从文件偏移 0 连续铺到 payload 末尾。
- **region**：segment 内部一种 dtype 的连续区间。浮点 region 查 NaN/Inf，整数 region 只计字节。
- **opaque**：已有 tensor 视图盖住、但没有数值解码规则的字节，例如 DeepSeek 打包 FP8。
- **padding**：segment 内视图没有盖住的字节，加上文件尾为 4KB 对齐补上的字节。

`已知 region + opaque + segment 内 padding = segment 长度`。`payload + 文件尾 padding = record 长度`。任一不等式不成立，这份 JSON 不能用来检查。

### 2.1 V4：一种组件一段

Attention、indexer key、scale 在 Store 里是先后写入的列。每列一个 segment。

```text
segment A   layer0 attention     BF16     整个 segment 是一个浮点 region
segment B   layer0 indexer key   INT8     整数 region，不查 NaN
segment C   layer0 indexer scale FP16     整个 segment 是一个浮点 region
文件尾      对齐到 4KB
```

### 2.2 V4.1：一整页里有多种组件

传输只登记页的 owner。MLA、indexer key、scale 是同一物理页上的别名。文件里仍然只有一个 segment，region 指向页内不同偏移。

```text
一个 segment = 物理页 4096 字节
┌─ 页头垫 ─┬─ BF16 MLA ─┬─ INT8 key ─┬─ FP16 scale ─┬─ 页内剩余 padding ─┐
│ padding  │ region     │ 整数 region │ region       │ padding             │
└──────────┴────────────┴─────────────┴──────────────┴─────────────────────┘
```

region 重叠时导出失败。没有单独的解码器，不能把同一段字节既当 BF16 又当 FP16。

2.1 和 2.2 是 FAWA。Direct 与 HLA 仍是「`tensor_size_list` 的一项一个 segment」。下面按同样的方式列出每一列是什么 dtype、查不查 NaN、垫落在文件的哪里。dtype 以该列注册视图为准；GQA 的 K/V 常见是 BF16，indexer 常见是 INT8。

### 2.3 Direct：不分层

`use_layerwise` 为 false 时，一个文件是一个 shard。5 维且第 0 维为 2 的张量拆成 K、V 两列；其余每个张量一列。各层按布局顺序摊平，再把整份列表重复 `blocks_per_chunk` 次。第 k 次的源地址是 `base + k × block_stride`。空的 indexer 槽不进入列表。一列在拷贝时已经是密排页，segment 内没有 stride 空洞，整个 segment 就是一个 region。4KB 补齐只在文件尾。

两层、每层 K/V、`blocks_per_chunk = 2` 时：

```text
segment 0   layer0 K   block 0   BF16    整个 segment 是一个浮点 region
segment 1   layer0 V   block 0   BF16    整个 segment 是一个浮点 region
segment 2   layer1 K   block 0   BF16    整个 segment 是一个浮点 region
segment 3   layer1 V   block 0   BF16    整个 segment 是一个浮点 region
segment 4   layer0 K   block 1   BF16    源地址 = segment 0 的地址 + block_stride
segment 5   layer0 V   block 1   BF16
segment 6   layer1 K   block 1   BF16
segment 7   layer1 V   block 1   BF16
文件尾      对齐到 4096                              padding，不在任何 segment 里
```

还有 indexer 或 scale 时，按布局顺序插在该层 K/V 之后。整数段只计字节，不查 NaN，和 2.1 的 INT8 key 一样。

### 2.4 Direct：分层

传给 Store 的 `tensor_size_list` 只是第 0 层的列宽。文件里每一层一个 shard：先把这份列宽重复 `blocks_per_chunk` 次，再补到 4096。补齐的那段是文件中部的 padding segment，`regions` 为空；下一层的 `file_offset_bytes` 等于下一个 shard 的起点。各层列宽必须相同，源地址换成该层自己的指针。

共享 indexer 的空槽留在每一层的列里，长度与真实槽相同。指针不是 0 时，按该视图的 dtype 成一个 region；指针为 0 时，整段是 padding，不产生 region。

两层、列是 K、V、indexer，`blocks_per_chunk = 2` 时，layer 0 的 shard 是：

```text
segment 0   K         block 0   BF16     整个 segment 是一个浮点 region
segment 1   V         block 0   BF16     整个 segment 是一个浮点 region
segment 2   indexer   block 0   INT8     有指针：整数 region；指针为 0：整段 padding
segment 3   K         block 1   BF16     源地址 = block 0 的地址 + block_stride
segment 4   V         block 1   BF16
segment 5   indexer   block 1   INT8     同上
segment 6   pad       补到 4096          padding segment，regions 为空
```

layer 1 的 shard 从下一个 4096 边界开始，列的顺序和长度与 layer 0 相同。文件尾不再另有一块垫；`record_size_bytes` 等于层数乘对齐后的 shard 大小。`YuanRong|Posix` 不包含这层 4096 垫，记录长度是各段张量字节之和乘 shard 数。

### 2.5 HLA

一列是一种 page，长度是该页的 `block_stride`。不分层时一个 block 是 `num_slots` 个 pair，文件里再重复 `blocks_per_chunk` 次。一个 pair 是同一编号上的每种页各一列。页内若还有多种组件，按 2.2 切 region；两种数值视图重叠则导出失败。

Qwen、Kimi 只有一种页，一个 pair 就是一层的一页。两层、`blocks_per_chunk = 1` 时：

```text
segment 0   pair 0 / 该层   full page    整个 segment 是一个 region，dtype 为该层视图
segment 1   pair 1 / 该层   full page    整个 segment 是一个 region，dtype 为该层视图
文件尾      不另做 4096 对齐
```

GLM 一个 pair 是 main 和 small 两页。两层时：

```text
segment 0   pair 0 main    main_page     该组拥有：一个 region；不拥有：整段 padding
segment 1   pair 0 small   small_page    全注意力拥有；mamba 不写，整段 padding
segment 2   pair 1 main    main_page
segment 3   pair 1 small   small_page    同上
```


---

## 3. 怎样算坏块

**NaN** （Not a Number）表示这个元素没有可用的数值。`0/0`、负数开方、`Inf - Inf` 都会产生它；一旦出现，后续运算通常也会变成 NaN。

**Inf** 表示无穷大，分正无穷和负无穷。非零数除以 0，或者结果大到该格式装不下，就会变成 Inf。

NaN 和 Inf 是浮点格式里的特殊编码，bf16、fp16、fp32、fp64 以及多种 float8 都有。整数和 `bool` 没有这两种值。

* **NaN 和 Inf 都有** ：bf16、fp16、fp32、fp64、`float8_e5m2`。符号位忽略，正负 Inf 都算 Inf，指数全 1 且尾数非 0 算 NaN。
* **只有 NaN，没有 Inf** ：`float8_e4m3fn` 的 NaN 是 `0x7F` 和 `0xFF`；`float8_e4m3fnuz`、`float8_e5m2fnuz` 的 NaN 只有 `0x80`；`float8_e8m0fnu` 的 NaN 是 `0xFF`。

| 状态                        | 判定                                                         |
| --------------------------- | ------------------------------------------------------------ |
| `nan_found`               | 某个浮点 region 里有 NaN。同时有 Inf 时仍用这个状态          |
| `inf_found`               | 没有 NaN，但有 Inf                                           |
| `invalid_size`            | 文件大小不等于 `record_size_bytes`                         |
| `incomplete`              | 浮点 region 是干净的，同时 `opaque_bytes > 0`              |
| `error`                   | 读失败、JSON 不合法、pipeline 不支持，或检查过程中文件被改写 |
| `no_nan_in_typed_regions` | 浮点 region 没有 NaN/Inf，且没有未解码字节                   |

INT8 等整数区间计入 `integer_bytes`，不查 NaN。`incomplete` 只说明还有一段没有解码规则，不能把它当成 KV 数值正确。有限数值是否和 Dump 前的源 KV 一致，不在这次检查里。

```mermaid
flowchart TD
  open[打开归档文件] --> size{大小等于 record_size_bytes?}
  size -->|否| badSize[invalid_size]
  size -->|是| scan[按扫描计划检查每个浮点 region]
  scan --> changed{检查期间文件被改写?}
  changed -->|是| err[error]
  changed -->|否| hasNan{NaN 计数大于 0?}
  hasNan -->|是| nan[nan_found]
  hasNan -->|否| hasInf{Inf 计数大于 0?}
  hasInf -->|是| inf[inf_found]
  hasInf -->|否| opaque{opaque_bytes 大于 0?}
  opaque -->|是| incomplete[incomplete]
  opaque -->|否| clean[no_nan_in_typed_regions]
```

issue 记录 `group_id`、`tail_block`、层名、组件、dtype、NaN/Inf 个数，以及首个异常在文件中的字节偏移。文件偏移 = segment 的 `file_offset_bytes` + region 的 `offset_bytes` + 区间内元素偏移。

---

## 4. JSON 契约

检查器依赖下表。模型名、包版本、rank 只供人对账，不参与位运算。

| 字段                                   | 作用                                                                                |
| -------------------------------------- | ----------------------------------------------------------------------------------- |
| `schema_version`                     | 当前为 1                                                                            |
| `byte_order`                         | `little` 或 `big`，按生成文件的平台解释位模式                                   |
| `connector`                          | 导出方类名                                                                          |
| `store.label`                        | FAWA 为 `FA` 或 `WA`，其他 connector 为该 Store 的名字                          |
| `store.pipeline`                     | 可检查的值为 `Cache\|Posix`、`YuanRong\|Posix`                                    |
| `store.raw_posix_supported`          | `false` 时检查器直接拒绝                                                          |
| `store.record_size_bytes`            | 归档文件应有的长度                                                                  |
| `store.payload_size_bytes`           | 全部 segment 长度之和                                                               |
| `store.trailing_padding_bytes`       | 文件尾对齐垫                                                                        |
| `store.storage_backends`             | 该 Store 的 Dump 根目录                                                             |
| `store.tensor_size_overrides_layout` | 标量 `tensor_size` 覆盖了真实分段时为 true，同时 `raw_posix_supported` 为 false |
| `segments[]`                         | 与 `tensor_size_list` 相同的顺序、文件偏移和长度                                  |
| `segments[].regions[]`               | 相对所属 segment 的 dtype、层名、组件和长度                                         |
| `runtime.rank` / `tp_size`         | 这份 JSON 属于哪个 worker                                                           |

记录长度用该 pipeline 真正落盘的大小，检查器不再自己做对齐：

- `Cache|Posix`：4KB 对齐后的 `block_size`。
- `YuanRong|Posix`：`tensor_size_list` 之和乘 shard 数。FAWA 一个文件一个 shard，所以等于 payload。

segment 必须满足：首段偏移为 0，之后每段紧接上一段，region 落在 segment 内且互不重叠，覆盖等式成立。导出阶段发现不满足就失败，不发布 JSON。

---

## 5. 从 tensor 视图切出 region

```mermaid
flowchart TD
  sizes[读取 Store 的 tensor_size_list]
  cols[按同样顺序取出每一列的源地址和 block stride]
  views[收集该 group 已注册的 tensor 视图]
  cut[视图与 segment 地址范围求交]
  kind{dtype 能否按数值解释?}
  region[写入 region]
  opaque[计入 opaque_bytes]
  pad[剩余字节计入 padding]
  check{segment 列表与 tensor_size_list 一致?}
  publish[原子发布 JSON]
  abort[导出失败，服务继续]

  sizes --> cols --> cut
  views --> cut --> kind
  kind -->|浮点或整数| region
  kind -->|打包 FP8 等| opaque
  region --> pad
  opaque --> pad --> check
  check -->|是| publish
  check -->|否| abort
```

切分规则：

1. 只看 block 0。内层连续维度合成一段；stride 中间的空洞留下来，不把空洞里的字节算进 region。
2. 视图的 block stride 必须和该列一致，并且地址范围与 segment 相交。
3. 浮点、整数视图成为 region。DeepSeek V4 / V4.1 的打包 FP8，以及 `fp8_ds_mla`、`nvfp4_ds_mla`，标成非数值，进入 opaque。
4. 同一物理页上的 K、scale、full alias 都保留。它们应切出页内不同区间。
5. 没有任何已注册视图盖住该 segment，导出失败。

FAWA 额外的列选择：

- FA 使用 `fa_group_ids`，WA 使用 `window_group_ids`。
- 没有 layout 或 `tail_tokens == 0` 的 group 跳过。
- 每个 tail block、layout 的每一列是一个 segment。
- WA 只有一个尾块时，源地址从块内的 token 偏移开始，对应部分尾窗。

Direct 和 HLA 不另写一套切分。它们只提供列描述：层名、dtype、指针、每 block 字节、block stride。列描述必须和拷贝路径使用同一份 layout 数据，再和 `tensor_size_list` 逐项对齐。Shared indexer 的 0 指针槽位原样留在列表里，避免和落盘错位。

---

## 6. 检查器

### 6.1 输入

一条命令接受一份 JSON，以及若干文件或目录。目录递归扫描，不跟随目录符号链接。同一条命令共用一份元数据，因此 FA 和 WA、不同 worker 的目录要分开跑。

目录扫描跳过 `.tmp`、`.health_probe`、`.same_fs_probe`。`.tmp` 是尚未 commit 的激活文件。点名传入 `.tmp` 报 `error`。PR #1702 目前只跳过 `.tmp`，探针文件会显示为 `invalid_size`；目标设计把这三类都跳过。

检查前后比较该文件的大小、mtime 和 ctime。中途被改写则报 `error`。

### 6.2 位模式

检查器不做浮点除法，只比较无符号位模式。符号位不参与判断。

| dtype                     | 宽度   | NaN                            | Inf                 |
| ------------------------- | ------ | ------------------------------ | ------------------- |
| `torch.bfloat16`        | 16 bit | 大于 `0x7F80`                | `0x7F80`          |
| `torch.float16`         | 16 bit | 大于 `0x7C00`                | `0x7C00`          |
| `torch.float32`         | 32 bit | 大于 `0x7F800000`            | `0x7F800000`      |
| `torch.float64`         | 64 bit | 大于指数全 1 且尾数为 0 的编码 | 指数全 1 且尾数为 0 |
| `torch.float8_e4m3fn`   | 8 bit  | `0x7E`、`0x7F`             | 无                  |
| `torch.float8_e5m2`     | 8 bit  | 大于 `0x7C`                  | `0x7C`            |
| `torch.float8_e4m3fnuz` | 8 bit  | `0x80`                       | 无                  |
| `torch.float8_e5m2fnuz` | 8 bit  | `0x80`                       | 无                  |
| `torch.float8_e8m0fnu`  | 8 bit  | `0xFF`                       | 无                  |

BF16 没有单独的 NumPy dtype，按 `uint16` 处理。字节序跟 JSON 的 `byte_order`。

### 6.3 为什么逐元素扫描慢

PR #1702 对每个元素调用 `struct.iter_unpack`，并且每个 region 单独 `seek`。BF16 下 1GB 大约有 5 亿个元素。Posix 又是一个 block 一个文件，总时间是文件数乘单文件的 Python 循环。

目标检查器把 CPU 扫描从逐元素循环改成向量比较。JSON 和判定结果保持不变。

```mermaid
flowchart LR
  json[一份 JSON] --> plan[校验并合并相邻同 dtype 区间]
  walk[递归列出归档文件] --> pool[线程池]
  plan --> pool
  pool --> read{记录不大于 32MB?}
  read -->|是| whole[整文件读入再切片]
  read -->|否| chunk[按 32 到 64MB 顺序读]
  whole --> npy[NumPy 位运算计数]
  chunk --> npy
  npy --> out[按遍历顺序输出异常行]
```

- 每份 JSON 只编译一次扫描计划。
- `--workers` 默认 `min(8, CPU 数)`。NumPy 释放 GIL，用线程即可。
- `--fail-fast` 在第一个 NaN 文件处停止。默认仍统计全部 NaN 和 Inf。
- 主线程按目录遍历顺序打印，退出码语义不变。
- 检查端依赖 NumPy。

详细策略：

扫描计划在读文件之前，把 JSON 里的 `segments[].regions` 收成一份区间表。整数区间只累计字节数。dtype 相同并且在文件里首尾相接的浮点区间合成一段，中间隔着别的 dtype 或 padding 就断开。比较次数等于合成后的段数，而不是 region 个数。

整文件读取是一个 block 文件一次读完。这些文件大约 1MB 到几 MB，都低于 32MB 的整读上限。读进内存后，各段是这块缓冲上的切片，不再按 region 去 `seek`。

NumPy 把每一段看成无符号整数数组，用现在的掩码和阈值做一次数组比较。bf16 按 `uint16` 解释。NaN、Inf 的个数，以及第一个异常字节的位置，算法和逐元素循环相同，只是不再为每个元素创建 Python 整数。

线程池按文件并行，`--workers` 默认 `min(8, CPU 数)`。一个线程比较时，其他线程可以继续读。打印仍按目录遍历顺序。`--fail-fast` 在发现第一个含 NaN 的文件后停止提交新文件；不加这个参数时，仍然扫完并给出全部计数。

### 6.4 输出和退出码

正常文件不打印。每个异常文件一行 JSON。输入里有目录时，最后一行是 `type: summary`，包含扫描文件数、跳过的临时文件数、各状态计数、NaN/Inf 总数、未解码字节总数和目录错误数。

至少检查了一个文件、全部为 `no_nan_in_typed_regions`、且目录遍历没有错误时，退出码为 0。存在异常、目录访问失败，或实际检查文件数为 0 时，退出码为 1。

---

## 7. Connector 怎么接入

region 切分只有一份。每个 connector 在自己的 `_create_store` 末尾，于 worker 角色下调用导出。

```mermaid
flowchart TD
  hook[Store 创建成功且 layout 已就绪]
  fawa[FAWA: FA 与 WA 各一份 JSON]
  direct[Direct 及其子类: 一份 JSON]
  hla[HLA: 每个 Store 一份 JSON]
  refuse[压缩 / EC / SGLang / Lite: 不发布可检查 JSON]

  hook --> fawa
  hook --> direct
  hook --> hla
  hook --> refuse
  fawa --> regions[同一套 region 切分]
  direct --> regions
  hla --> regions
```

| Connector                                          | 一条记录里有什么                                                                                                                                                                                       | 挂载点                                                   |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------- |
| `UCMFAWAConnector`                               | 一个 shard。FA、WA 各一份。含尾窗和 V4.1 整页                                                                                                                                                          | `UCMFAWAConnector._create_store`，PR 已接入            |
| `UCMDirectConnector` 及 LayerWise、CP、PD、Blend | `use_layerwise=false` 时，`tensor_size_list` 再重复 `blocks_per_chunk`。`true` 时一个文件多层，每层一个 shard，层内同样乘 `blocks_per_chunk`，再补到 4KB。层间垫是文件中部的 padding segment | 只挂 `UCMDirectConnector._create_store`                |
| `UCMHybridLinearAttentionConnector`              | 按 page column 落盘。BLNHC 一页里有多层，页内再切 region                                                                                                                                               | HLA 自己的 `_create_store`，它不调用 Direct 的创建函数 |

压缩 pipeline 可以导出诊断 JSON，但 `raw_posix_supported` 必须为 false。检查器看到 false 就拒绝，不去把压缩字节当成 BF16。EC、SGLang、Lite 没有这套已注册视图，不进入该导出。

文件名：`kv-cache-<主机名>-<PID>-<connector>[-FA|WA].json`。

---

## 8. JSON 和 Dump 目录如何对应

默认 `data_dir_shard_bytes = 3` 时，block 文件在 `<后端>/<三位十六进制>/<文件名>`。把 JSON 里的 `storage_backends` 整目录交给检查器即可，递归会进入分片目录。

```text
kv-cache-host-pid-UCMFAWAConnector-FA.json  -->  <backend>/fawa_fa/
kv-cache-host-pid-UCMFAWAConnector-WA.json  -->  <backend>/fawa_wa/
kv-cache-host-pid-UCMConnector.json         -->  <backend>/
PP 某个 stage 的 JSON                        -->  <backend>/pp_<pp_rank>_l<起始层>-<层数>/
```

`runtime.rank` 和 `record_size_bytes` 对应该 worker。多个 rank 共用一个后端时，别的 rank 写出的文件大小不同，会报 `invalid_size`。模型、量化、并行配置或 UCM 版本变化后，使用新进程导出的 JSON。

---

## 9. 落地顺序

1. **检查器加速。** 扫描计划、整文件读取、NumPy、线程池、`--fail-fast`。用 PR 已有测试锁住第 3 节的判定，并增加一条大块 BF16 的耗时对照。这一步不改 JSON，也不改服务端。
2. **抽出列描述。** Direct/Layerwise 接入，补上 shard 中部 padding 和 `blocks_per_chunk` 重复的单测。
3. **HLA。** 页内 region 复用第 5 节，补整页别名用例。
4. **文档。** 说明 NumPy 依赖、支持的 connector、拒绝压缩字节，以及探针文件会被跳过。

第 1 步完成之前，PR #1702 的标准库检查仍然正确，只是在大目录上慢。
