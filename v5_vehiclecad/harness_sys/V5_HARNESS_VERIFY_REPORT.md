# V5 Harness 架构瘦身、并发调度与单变量 Verify 消融验收报告（盲审硬化版）

> **认识论上限与审计状态**：本报告全部原始数字直接核对自冻结底账（[tool_concurrency_bench.json](tool_concurrency_bench.json)、[ablation_results.json](ablation_results.json)、[episodes.jsonl](_ablation_work/episodes.jsonl)），已经跨家族盲审（Codex `gpt-6.2-astra xhigh`，[ASTRA_HARNESS_AUDIT.md](ASTRA_HARNESS_AUDIT.md)）签核 **`VERIFIED_PASS`**（**0 open P0, 0 open P1，全部 9 项义务关闭**，独立复跑 **62/62 `pytest` 全绿**，118.55 s）。真机消融共 26 局独立运行，**按配置单价与返回 usage 估算总费 `$2.4152 USD`**（含 2 次探活 `$0.000142`、26 局 `$2.415047`，无供应商账单发票；远低于 `$10.00` 红线）。真机实验声明上限严格锁定为 **`claim_ceiling: "pilot"`**（小样本单种子描述性观测，**不作总体或单一因果机制认证**）。

---

## 1. V5 Harness 架构与隔离边界（诚实区分本地开发态与 Linux 物理气隙）

```mermaid
flowchart LR
  subgraph S["Concurrent Orchestration (concurrent_runner.py + run_verify_ablation.py)"]
    RL["ModelRateLimiter + RetryPolicy<br/>(Per-Model Semaphore / 429 Retry-After)"]
    ST["AtomicJsonlStore<br/>(fsync + Tail/No-NL Repair + (episode_id, config_hash) Resume)"]
    BD["In-Flight USD Reserve + Non-Overwriting Vault Attempt History"]
    RL --> BD --> ST
  end

  subgraph GEN["Generation Plane (Read-Only public/ — Pinned Assets Root)"]
    INSP["CompactInspectToolkit (compact_inspect_api.py)<br/>overview / query_faces_paginated / clearance / section<br/>Unified <= 1536 B Encoder (Success & Errors) + Open Shell B-Rep"]
    RSV["InspectionBudgetReserve<br/>(Reserve Last 2 Rounds / 32,768 Tok -> Wired in Post-Audit Dispatcher)"]
    VFY["Tiered Verify Engine (verify_feedback_engine.py)<br/>V0_EXIT_ONLY | V1_STRUCTURAL_TOPO | V2_SPATIAL_HOTSPOT<br/>Same Binary + Parity/Provenance Guard + <= 1536 B + Zero Judge Keys"]
    RSV --> INSP
  end

  subgraph EVAL["Read-Only Independent Judge Plane (cad_harness)"]
    VLT["EvalVault (Frozen solution.py + SHA-256)"]
    S5A["Layer 5A Exporter (Nominal + Hidden ECO)"]
    S5B["Layer 5B Read-Only STEP Judge (private/contract.json)"]
    VLT --> S5A --> S5B
  end

  ST --> GEN -->|"Freeze"| VLT
```

- **隔离与泄题边界（P0-2 诚实界定）**：
  1. **本机 26 局真机消融运行在 Windows `LocalSubprocessBackend`（`isolation_level = "process_only_dev"`）**：仅做环境变量白名单、路径校验与不挂载 `private/`，**并非操作系统强制的文件系统/网络物理气隙**；真正物理气隙须在 Linux 上启用 `BwrapAirGapBackend` / `DockerAirGapBackend` 并通过在线访问拒绝与断网实测认证。
  2. **白名单与临时目录**：所有持久化产出均在 `v5_vehiclecad/harness_sys/` 内；历史 26 局真机与离线对照曾使用 OS 默认临时目录存放短暂草稿/Verify 作业目录。审计后已在 `verify_feedback_engine.py` 与 `run_verify_ablation.py` 接入 `scratch_root` 约束（收敛至 `_ablation_work/tmp/`，但未修改的外部 `cad_harness.LocalSubprocessBackend` 子进程仍自建默认临时工作目录，彻底写隔离需 Linux 容器后端）并加固 `_list_public_step_assets` 校验 `public/assets` 符号链接逃逸（见 `test_p0_2_*` 回归测试）；26 局审阅记录中未见任何 `private/` 读取。

---

## 2. 工具瘦身实证（真实北汽 B31 资产）与离线并发/断点续跑压测

### 2.1 真实北汽 B31 T2 STEP 资产离线压缩实证（11 文件：9 开放壳 + 2 禁入实体）

| 指标 / 代表性资产 | 对比基线 | V5 `compact_inspect_api` 实测 | 压缩比 / 边界说明 |
| :--- | :---: | :---: | :--- |
| **11 个 B31 资产总览总字节** | 121,665 B（全量面表） | **7,556 B**（11 次总览均值 **686.9 B**） | **16.10×** |
| **30 次混合调用池均值**（11总览+11首页+5间隙+3截面） | 28,000 B（假设 7×4,000 字符） | 19,897 / 30 = **663.2 B**（7 次期望 **4,642.6 B**） | **6.03×**；最大载荷 **866 B ≤ 1,536 B** |
| 2.91 MB `Part_049.step` / 2.93 MB `Part_135.step` | 43,940 B / 35,517 B | **707 B** / **703 B**（overview） | **62.15×** / **50.52×** |
| 0-厚度开放壳 B-Rep 精确最小距离（`BRepExtrema`） | 实体布尔对 0 厚度壳失效 | `Part_049↔keepout_retractor`: **8.936 mm**；`Part_049↔Part_135`: **2.220 mm** | 原生兼容，载荷 342–354 B |

- **历史真机 vs 审计后硬化范围界定（P0-3）**：26 局历史真机试点运行的是单函数 `inspect_public_geometry` 分发器，未调用 4 工具完整集与 `InspectionBudgetReserve`；审计后已在模型可见工具 Schema 中显式声明 `action`/`cursor`/`asset_b`/`z_mm`、修复 `query_faces_paginated` 游标（`"offset:5"`）原样回传、将 `inspect_public_geometry` compact 模式的**全部返回路径（含超长缺失资产名与路径穿越报错）**统一收口到单界限编码器 `_pack_compact_inspect_response`（硬锁 `<= 1,536 B`），并将真实 `CompactInspectToolkit` 4 方法（含截面切片）与可选 `InspectionBudgetReserve`（CLI 默认关闭以保持与历史 26 局配置一致，开启时仅门控 `inspect_public_geometry`，不拦截最大 24,000 字符的 `read_public_file` 文本读取，如 S3 基线 4,693 B）接入 `SingleVariableAblationHarness`（`test_p0_3_*` 实测覆盖）。

### 2.2 并发调度、限流退避与崩溃续跑（合成基准 + 审计后主线接线）

| 验证维度 | 实测观测（精确分子/分母） | 适用边界（P0-4 / P1-1 / P1-5） |
| :--- | :--- | :--- |
| **合成场景 A：24 局并发+故障注入** | 并发 **0.641 s** vs **公式建模串行基线 3.060 s**（**4.77×**）；成功 **24/24**，峰值并发 `3/3/3`，独立目录 **24/24**；5 次重试（3×429 + 2×503）、`Retry-After` **3/3**、退避 0.2077 s | 合成离线压测；线程超时为**协作式取消**（发 `cancel_event` 并释放调用方，非协作计算任务需子进程/容器强杀） |
| **合成场景 B/C：超时与截断续跑** | B：成功 **3/4**、超时 **1/4**（0.172 s）；C：完成 14 局后注入 1 损坏尾行，修复 **1/1**、跳过 **14/14**、续跑 **10/10**、最终 **24/24** | 审计后修复 `AtomicJsonlStore`：即使损坏行=0、末行有效 JSON 缺 `\n` 也强制原子补齐（`test_atomic_jsonl_store_repairs_valid_json_missing_trailing_newline`） |
| **审计后主线接线 (`run_verify_ablation.py`)** | 历史 26 局曾用裸 `ThreadPoolExecutor` + 仅按 `episode_id` 续跑；审计后已接入 `AtomicJsonlStore`、`ModelRateLimiter`、全量 `config_hash` 绑定（默认真机网关绑 `base_url`；自定义注入传输无显式版本化 `execution_source_id` 时自动禁用缓存复用以防工厂配置陈旧命中；同时绑 `enable_inspect_budget_reserve`、`compact_inspect_api.py`、全部 16 个 `cad_harness/*.py` 含 `s2_assembly_plugin.py`、`private/` 及 `contract.json` 引用的外部 STEP）、原子创建式非覆盖 `vault/<id>__attempt_k_*`、`probe_live_models` 公共入口持久化 `probe_ledger.jsonl` 与严格前瞻性在途预算准入 | **作用域限于单调度器进程内并发**（多进程启动需外加 OS 文件锁；未捕获异常在落盘前中断时的在途用量不计入本地账本）；已实证截断修复、未版本化工厂字典禁用复用、版本化传输跨可变计数器稳定续跑、S2 裁判绑定、外部引用失效、独立探活+重启累计与 `$0.75/$0.50` 预算边界 |

---

## 3. 单变量 Verify 与 Inspect 消融实证（`claim_ceiling: "pilot"`，全量配对明细）

### 3.1 单变量不变量锁（对照历史 Exp 3 五变量混杂）与离线正负对照（`$0`）
- **配置锁**：全臂冻结同二进制 `verify_feedback_engine.py`、同 4 工具 Schema、同系统提示词模板、`max_rounds=6`、`max_completion_tokens=16384`、`temperature=0.0`、`seed=0`、`enable_rollback=False`；审计后新增 `instrumented_openai_chat_transport`（逐次 HTTP 重试记录有效请求体 SHA-256 与状态码）及 `assert_runtime_experiment_provenance`（强拒缺格子、跨任务二进制/Schema 漂移、单元格内 `user_prompt_sha256` 漂移、逐轮 `resolved_models_per_turn` 缺模型/局内切换/跨臂漂移及空值或漂移 `seed_accepted`），并记录每轮分发后 `candidate_sha256_post_dispatch` 与工具入参/回执哈希（P1-2 / P1-5）。
- **离线对照（5 份夹具程序 / 4 个对照族，共 15/15 回执，均 ≤793 B）**：水密正例 `V0(129 B) < V1(440 B) < V2(752 B)`；静态违规/语法错两份负例在 V1 静态门禁拦截（176–293 B，V1/V2 除档位标签外内容相同）；开放壳 2 断块负例检出 `free_edges=8, n_components=2` 及 `free_edge_cluster_bbox`（注：smoke 3/3 但 bbox 变化为 0，提示 smoke 构建成功不代表响应 ECO）；实穿 `keepout_harness.step` 负例在 V2 准确报 `min_dist_mm=0.0` 及热点 `[1655.0,-696.0,150.0]`（758 B），并测得 0-厚度开放壳 `Part_049`/`Part_002` 距离 `1.137 / 175.668 mm`。

### 3.2 真机 Verify 配对明细表（24 局 = 2 模型 × 4 任务 × 3 档，按有无公开 STEP 邻件分层）

| 分层 & 任务 ID | `deepseek-v4-pro-0813` (`V0 / V1 / V2`) | `qwen4-max` (`V0 / V1 / V2`) | 分层汇总 Strict (`V0 → V1 → V2`) | 公开 STEP 资产说明 |
| :--- | :---: | :---: | :---: | :--- |
| **含公开 STEP 邻件**：`V4_T2_L3_B31_PROPAGATED_BBZ` | `0 / 0 / 0` | `0 / 0 / 0` | **含 STEP 层 (`n=4`)**：<br>**`1/4 → 2/4 → 1/4`** | 复用同一组 11 个 B31 STEP（题面含座面坐标与通道定义） |
| **含公开 STEP 邻件**：`V4_T2_L4_B31_9OF10_NODE` | `0 / 1 / 1` | `1 / 1 / 0` | *(V2 相对 V1 净变化 `-1`)* | 同上 11 个 B31 STEP |
| **无公开 STEP 邻件**：`V4_T1_L2_CLEVIS_LOCAL_X` | `0 / 0 / 1` | `1 / 1 / 1` | **无 STEP 层 (`n=4`)**：<br>**`1/4 → 2/4 → 4/4`** | 无 STEP 邻件（`spatial_hotspots=[]`） |
| **无公开 STEP 邻件**：`S3_C71KB__G_5` | `0 / 0 / 1` | `0 / 1 / 1` | *(V2 相对 V1 两例净增均在此层)* | 无 STEP 邻件（`spatial_hotspots=[]`） |
| **全部 4 题汇总 (`n=8` 配对)** | **0/4 (11.42) → 1/4 (38.30) → 3/4 (75.00)** | **2/4 (68.56) → 3/4 (75.00) → 2/4 (65.12)** | **Strict `2/8 → 4/8 → 5/8`**<br>Built `6/8 → 6/8 → 7/8`；均分 `39.99 → 56.65 → 70.06` | 最大 Verify 载荷 `141 / 462 / 755 B`；估算费 `$0.528 / $0.747 / $0.742` |

- **暴露率、未改基线与退化披露（P0-1 / P1-2 / P1-3）**：
  - **有效暴露**：26 局中 `24/26` 调用了 Verify、`23/26` 在后续模型轮次前看到了 Verify 回执；在 16 次 V2 调用中，**仅 `4/16` 同时满足“构建成功且任务含 STEP 邻件”**（其中 1 次发生在末轮）。因此**不能将 `4/8 → 5/8` 归因于公开资产空间热点机制**。
  - **S3 未改基线与复用**：`S3_C71KB__G_5` 原始公开基线代码直接评分为 `Built 1/1, Strict 0/1, Score 0.00, 0/8 ECO`；6 局 S3 候选零精确字节/AST 复制（`0/6`），按非空非注释行有序匹配复用率为 `65–81/94` 行（允许的基线编辑复用）。另 3 题无不变输入基线（预检 `3/3` 为作者正例，预检采样 2,500 vs 真机 4,000）。
  - **退化与遥测异常**：26 局含 **6/26 退化样本**（2 空提交 + 3 忽略 ECO 的固定方块 + 1 verbose 占位异常；Stage 5B `anti_dead_param=False` 占 `4/19` 已评局、`7/26` 缺失）。反馈前存在首轮遥测波动（`qwen4-max` T2-L4 同 2,731 prompt tok 下首轮 completion 为 `70/3,764/3,871`；`deepseek` T2-L3 首轮 prompt 为 `1,893/1,893/1,909`），且 132 轮中有 11 轮供应商回报 `reasoning_tokens` 超出 `completion_tokens` 1–6 tok（总计未重复计入）。

### 3.3 真机 `inspect_mode` 对照（`qwen4-max`，固定 `V1_STRUCTURAL_TOPO`，2 道 B31 T2 题）

| `inspect_mode` | Strict / Built / 均分 | 累计 Prompt Tok（均值） | 累计 Total Tok（均值） | 最大 Inspect B | 估算费 (USD) | 真实停止条件与复用说明（P0-1） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`compact`** *(复用 V1 两组 Qwen T2 运行)* | **1/2** / **2/2** / **50.00** | 87,731 (**43,865.5**) | 119,832 (**59,916.0**) | **946 B** (6 次) | **$0.1472** | `submitted` / `max_rounds`；复用 `verify_ablation__V1_STRUCTURAL_TOPO` 对应 2 局 |
| **`legacy_verbose`** *(新跑 2 局)* | **0/2** / **0/2** / **0.00** | 414,542 (**207,271.0**, **4.73×**) | 442,535 (**221,267.5**, **3.69×**) | **32,603 B** (14 次) | **$0.3988** | **2/2 触发本地累计用量阈值 `prompt+completion >= 180,000`**（215,606 与 226,929 tok，在计费返回后、工具分发前中止，L4 末次写入未分发；**非供应商上下文窗口拒收**） |

### 3.4 三栏认识论隔离表（Epistemic Gate）

| 观测事实 (Observed Facts) | 工作假设与证伪条件 (Working Hypothesis & Falsification) | 已验证工程能力 (Verified Engineering Scope) |
| :--- | :--- | :--- |
| 1. 24 局 Verify 试点汇总 Strict `2/8→4/8→5/8`（均分 `39.99→56.65→70.06`），但分层拆解后 **V2 相对 V1 的两处净增均位于无 STEP 邻件任务（`2/4→4/4`），而在含 STEP 邻件的 4 对任务上为 `2/4→1/4`**。<br>2. `inspect_mode` 2 题配对中，`compact` 累计 Prompt Token 为 `legacy_verbose` 的 `1/4.73`，后者 2/2 触发本地 180k 累计用量截断。<br>3. 全 26 局估算费 `$2.4152 USD`（含 2 次探活），0 终端 API/裁判错。 | **假设**：(a) V1 结构化拓扑与 V2 自由边/空间信息对不同模型收益异质，且当前小样本无法将“公开资产热点”与“自由边诊断/首轮随机性”剥离；(b) `compact` 编码在同几何内容下可降低累计上下文膨胀。<br>**证伪条件**：在固定首轮草稿与确定性检查点上，对含异构实车 STEP 的 `n≥16` 任务独立开关 `spatial_hotspots` 与 `free_edge_cluster_bbox`（以及独立控制载荷长度 vs 内容）；若空间热点在含邻件分层上仍无正增益，则否定 V2 资产热点机制假设。 | 1. **Compact 几何与 Verify 载荷硬界限**：在 `compact_inspect_api.py` 与 `verify_feedback_engine.py` 覆盖的 `inspect_public_geometry`（compact 模式，含报错分支）及 `write_and_verify_solution` 回执上，经 12 禁用键清单、正则宿主机路径脱敏与 UTF-8 字节检查硬锁 `<=1,536 B`（不覆盖 24k 字符上限的 `read_public_file` 文本读取）；B31 离线压缩 16.10×。<br>2. **单进程主线续跑与配置溯源**：审计后主线在单调度器进程内实证接入 `AtomicJsonlStore`（含缺换行修复）、含执行源与外部评判引用文件的 `config_hash` 续跑、原子防覆写 vault、持久化探活账本 + 前瞻预算准入与跨任务/有效模型溯源校验（62/62 `pytest` 通过；物理气隙需在 Linux `bwrap`/`docker` 环境另行实测认证）。 |

---

## 4. 交付物清单（全部位于 `v5_vehiclecad/harness_sys/`）

- [compact_inspect_api.py](compact_inspect_api.py) · [concurrent_runner.py](concurrent_runner.py) · [verify_feedback_engine.py](verify_feedback_engine.py) · [run_verify_ablation.py](run_verify_ablation.py)
- [test_tool_concurrency.py](test_tool_concurrency.py)（27/27）· [test_verify_ablation.py](test_verify_ablation.py)（35/35）— **合并 62/62 passed (118.55 s，Astra 独立复跑 `-B -p no:cacheprovider` 验证)**
- [tool_concurrency_bench.json](tool_concurrency_bench.json) · [ablation_results.json](ablation_results.json) · [ASTRA_HARNESS_AUDIT.md](ASTRA_HARNESS_AUDIT.md) · [V5_HARNESS_VERIFY_REPORT.md](V5_HARNESS_VERIFY_REPORT.md)
