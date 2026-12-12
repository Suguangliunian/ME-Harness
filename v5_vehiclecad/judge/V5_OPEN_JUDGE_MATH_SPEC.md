# V5 开放题型 Judge 数学规范（老板 3 分钟速览版 · 盲审硬化版）

> **定位**：VehicleCAD-Bench V5 开放多解工程题（T2 `N-1 → 补第 N 件`、T4 紧包络多工况结构设计、非唯一外形 ECO）的统一数学裁判方案。
> **底账与原型**：[l3_lit_survey.md](l3_lit_survey.md) · [open_judge_proto.py](open_judge_proto.py) · [proto_verification.json](proto_verification.json) · [ASTRA_JUDGE_AUDIT.md](ASTRA_JUDGE_AUDIT.md)（经 Codex Astra 跨家族盲审后逐条清零 7 P0 + 4 P1，**18/18 pytest 全绿**，确定性导出）。

---

## 1. 范式切换：确定性唯一 GT 指标 vs 开放多解可行流形指标

| 维度 | 传统唯一 GT 指标（DeepCAD / CAD-Recode / BrepGen / AutoMate 等） | V5 开放可行流形指标（Deb 可行优先 + 物理尺度违约 + 精确帕累托前沿） |
|---|---|---|
| **裁判对象** | 单个静态参考外形（唯一 STEP / 点云 / 参考特征树） | **可行设计流形** $\mathcal{F}=\{x\mid \text{全量离散+物理契约通过}\}$ 与绑定实测的工程目标 $\mathbf{f}(x)$ |
| **核心量规** | Chamfer Distance (CD)、Volumetric IoU、Surface F1、MMD/COV/JSD | 硬门禁 $F(x)\in\{0,1\}$、无量纲违约 $(V_\infty,V_{2,\text{meas}},V_{2,\text{LB}})$、精确 Pareto 前沿与归一化 HV |
| **异构创新解（Witness #2）** | 拓扑与外形大幅偏离唯一 GT 时易被 CD/IoU 误判 | **零 GT 外形距离依赖**（模拟验证中，将 `C02` 诊断 CD 从 `0` 调至 `500 mm` 其全部评分子段保持不变） |
| **工程废品 / 造假** | *历史项目记录*：`B31/Part_100` 双层重叠壁 CD=`0.008 mm`；`045` 缺面 Surface F=`0.9978`；`Exp 09` 104 张散面四边形 CD=`0.032 mm` | 裁判归属的连通流形拓扑 + 局部有向 ECO + 反坐标走私 + 实体通止规隔离至 Tier 4（*检出精度须在真实适配器双盲对照中实测*） |
| **失败区分度** | Round 4 遗留加权分在 37 局先导面板上全塌缩为 `0` 或 `100` | 同量纲物理尺度保留缺陷大小、位置与双分母覆盖率；早崩/欠测绝不能骗取 $V=0$ |

---

## 2. 三层开放可行流形 Judge 数学框架（严格公式 + 大白话）

**前置 · Layer 0 冻结非空契约与 `UNGRADABLE` 隔离**：每个工程契约必须非空（$|K_{\text{req}}|\ge 1$、唯一必需状态集 $|S_{\text{req}}|\ge 1$），带 SHA-256 指纹绑定批处理与系统聚合；每条义务显式分离**物理值域**（如干涉体积/应力/质量/净空 $\ge 0$，拒收 `-500 mm³` 等物理不可能读数）与**工程容差区间 $A_{ks}$**；同语义 ID 别名按**同量纲相对容差**（$|a-b|\le 10^{-12}\max(s_k,|a|,|b|)$，无固定原始单位常量）去重。经裁判侧明确归因（带 `infra_provenance` 与原因）的求解器/缺资产故障一律隔离为 `UNGRADABLE`（$F=\text{None}$），不混入有效评分分母。

### 层 1：可行域硬门禁 $F(x)\in\{0,1\}$（“能不能装上车、靠不靠谱”）
$$F(x)=\mathbf{1}\!\left[\,G_{\text{deliv}}\land G_{\text{conn-manifold}}\land G_{\text{anti-cheat}}\land \big(c_{\text{obs}}=c_{\text{state}}=1\big)\land \forall(k,s)\in K_{\text{req}}\big(y_{ks}\in A_{ks}\land \text{status}_{ks}\text{ 一致}\big)\land \mathbf{f}(x)\in[\mathbf{l},\mathbf{r}_{\text{ref}}]\,\right]$$
- **直觉与关键定义**：一票否决的质量底线——① 交付接口与反走私通过；② **水密连通流形实体**（要求单一连通分支 `components=1`，**明确允许合法螺栓通孔 / 减重孔 `genus >= 0`**，绝非数学“单连通 $\pi_1=0$”）；③ 全部必需状态（名义+单参+联合）与义务 `100%` 实测覆盖、残差为 `0` 且状态标签与残差一致（杜绝隐藏未命名约束）；④ 委托目标 $\mathbf{f}(x)$ **直接由绑定实测义务聚合派生**（任何与实测矛盾的摘要字典即刻报错拒收）。边界不确定度（$|y-b|\le u$）显式标出 `boundary_indeterminate` 供复测/加密网格仲裁，确定性原型按点估计裁决；里程碑深度 $d\in\{-1,0,\dots,5\}$（Stage 0 交付失败为 `-1`）。**主榜头号指标永远是严格通过率 `pass@1`**。

### 层 2：有物理尺度的无量纲违约度 $V(x)$（“没过的话，差了多少？绝不塌缩全 0”）
对每条已实测义务 $(k,s)\in K_{\text{meas}}\subseteq K_{\text{req}}$，用**事前冻结的同量纲正物理尺度 $s_k>0$** 归一化：
$$e_{ks}=\max(0,\,L_{ks}-y_{ks},\,y_{ks}-U_{ks}),\quad v_{ks}=\frac{e_{ks}}{s_k},\quad V_\infty=\max_{K_{\text{meas}}}v_{ks},\quad V_{2,\text{meas}}=\sqrt{\frac{1}{|K_{\text{meas}}|}\sum_{K_{\text{meas}}} v_{ks}^2},\quad V_{2,\text{LB}}=\sqrt{\frac{1}{|K_{\text{req}}|}\sum_{K_{\text{meas}}} v_{ks}^2}$$
- **尺度铁律（Round 4 Kimi T2-L3 实盘算例）**：$s_k$ 须具明确工程意义（最小净空 $c_{\min}$、许用应力 $\sigma_{\text{allow}}$、公差半宽 $\tau$、套筒插入扫掠体积 $\pi R^2 L$），**绝不除以内核数值容差**。历史记录中 Kimi T2-L3 在名义与 $\pm Z$ 态均报 `BB1/BB2` 阻塞 `215.34 mm³`（因日志截断，其余量规须回放确认；下方 `C07` 仅复现单套筒 `BB1` 阻塞量级）：净残差 `215.09 mm³` 除以 $\pi\cdot 8^2\cdot 29.8\approx 5991.65\text{ mm}^3$ 得 $v\approx 0.03590$（阻塞 3.59% 通道，仍严格 $F=0$），避免错除 `0.25` 暴涨成 `860.36`。
- **双覆盖率、真下界与防钻空四档统一排序**：分别公布义务覆盖率 $c_{\text{obs}}=|K_{\text{meas}}|/|K_{\text{req}}|$、状态覆盖率 $c_{\text{state}}=|S_{\text{prov}}|/|S_{\text{req}}|$ 与 $c_{\min}=\min(c_{\text{obs}},c_{\text{state}})$。欠测时 $V_\infty$ 与 $V_{2,\text{LB}}$ 是**严格单调下界**（而 $V_{2,\text{meas}}$ 在补测零违约项时可能下降，非下界）。`deb_compare` 与 `evaluate_batch` 共用同一**精确可传递键值**分四档：**Tier 1 可行 $\succ$ Tier 2 诚实全测不可行（按 $(V_\infty,V_{2,\text{meas}})$） $\succ$ Tier 3 诚实欠测 $\succ$ Tier 4 早崩/断块/作弊**，零矛盾且杜绝 0 实测早崩反超近失解。

### 层 3：可行域内精确帕累托前沿、统一超体积与 Deb 支配序（“都合法，谁工程更好？”）
- **无委托目标时严格并列**：对 T1/T3 等纯达标题，所有 $F=1$ 解严格 **TIE**（`rank=1, HV=None`）。
- **有委托最小化目标向量 $\mathbf{f}(x)$（由绑定实测义务派生）**：
  1. **精确可传递 Pareto 前沿 + 解耦的 $\boldsymbol{\varepsilon}$ 不确定度诊断**：前沿排序采用**精确标准 Pareto 支配**（无模糊容差，任意维度严格可传递、绝无环路、每个 Front 1 成员被支配数为 0，且恒有 $\operatorname{HV}(\text{Front }1)=\operatorname{HV}(\mathcal{F}_{\text{all}})$）；FEA/量测噪声带 $\boldsymbol{\varepsilon}$ 通过独立的 `assess_pairwise_indifference` 输出成对不确定度标签（或按 Laumanns et al. 2002 预注册整数网格盒 `pareto_box_dominates` 做可传递分桶）。
  2. **统一精确归一化超体积**：以契约硬上限盒 $\mathbf{r}_{\text{ref}}$（如 `0.620 kg, 1.50 mm`）映射为 $\mathbf{1}$，单解与集合共用同一 `[0,1]^m` 精确无容差剪枝实现 $\operatorname{HV}_{\text{norm}}(S)=\Lambda(\bigcup_{\tilde{\mathbf{f}}\in S}[\tilde{\mathbf{f}},\mathbf{1}])\in[0,1]$（100% 单位缩放不变）。**严谨限定**：HV 仅在**参考盒内部（$\tilde{\mathbf{f}}<\mathbf{1}$）**严格单调（落在参考面 $\tilde{f}_j=1$ 上退化为 `0`），依赖固定参考点，仅作同一契约内的前沿参考，绝不当跨题 0–100 分。
  3. **系统级联合达标率**：跨系统比较使用单位协变的精确比较 $P(F=1\land \forall j, f_j(x)\le t_j)$（拒收 `NaN/inf` 目标），防止“9 败 1 侥幸超轻”击败稳健系统。

---

## 3. 为什么绝不滥用无物理单位的拍脑袋 0–100 加权分？

Round 4 先导面板（9/16 题、seed 0 共 **37 局**）全塌缩为 **`24 局=100、13 局=0、0 个中间分`**（适用分支默认权重式 $C=100\,I_{\text{cat}}(0.35U_{\text{static}}+0.25U_{\text{topo}}+0.40u)(0.30+0.70u)$；主榜外 W2 控制件曾在 T4 得 `29.36`）：① 底部 `anti_dead_param=(effective_passed_variants>0)` 将因扳手阻塞 `0/2` 的 Kimi 一刀连乘归 `0`，与缺接口的 DeepSeek 混为一谈；② 顶部各子效用达标即平台饱和 `1.0`，24 局合法解全挤 `100` 无优劣区分；③ `(0.35,0.25,0.40)` 无物理汇率且 $u$ 重复计权两次，无法通过顶会与工业审稿。

---

## 4. 12 场景构造夹具模拟验真速览（100% 取自 `proto_verification.json`）

> **验证边界与诚实声明（`simulation_only`）**：本表为固定复合契约 `V5_T2T4_B31_DUAL_LOAD_MOUNT` 下 **12 组构造夹具的模拟计数**（未调用实车 OCCT/CalculiX，不代表真实模型通过率或真实检测器精度）。
> **18/18 pytest 全绿（覆盖全部 7 P0 + 4 P1 回归）**：① SI 单位缩放（含联合达标与跨阈别名冲突检验）最大误差 **`5.55e-17`**；② 篡改 `C05` 目标字典即刻报错拒收、删去 `C02` 字典仍精确派生 `(0.460, 0.98)`；③ 2D/3D 传递性与无环路实证 + Astra 3 点 `0.5±1.6e-15` HV 零塌缩回归；④ `C02` CD 扫 `0/18.5/500 mm` 全部评分子段一致；⑤ 仅名义控制（`obs=5/11, state=1/4, min=0.25`）与全空状态（`cov=0.0, Tier 4`）均严禁静默通过；⑥ `UNGRADABLE` 强制裁判归因并隔离分母。

| 排名 | 夹具 ID | $F$ | Tier / Front | 深度 | 覆盖 `(obs,st)` | $V_\infty$ | $V_{2,\text{meas}}$ / $V_{2,\text{LB}}$ | 派生目标 `(m kg, u mm)` | 单解 HV | 诊断 CD | 核心验证点（模拟） |
|---:|---|:---:|:---:|:---:|:---:|---:|---:|---|---:|---:|---|
| 1 (并列) | `C03_feasible_pareto_superior` | **1** | T1 / **F1** | 5 | 1.00, 1.00 | 0.0000 | 0.0000 / 0.0000 | `(0.410, 0.72)` | 0.1761 | 14.2 | 轻量化高刚度，精确支配 C01/C02/C05 |
| 1 (并列) | `C04_feasible_pareto_tradeoff` | **1** | T1 / **F1** | 5 | 1.00, 1.00 | 0.0000 | 0.0000 / 0.0000 | `(0.365, 0.86)` | 0.1755 | 21.7 | 更轻略柔，与 C03 互不支配共居 F1 |
| 3 (并列) | `C02_alt_topo_witness2` | **1** | T1 / **F2** | 5 | 1.00, 1.00 | 0.0000 | 0.0000 / 0.0000 | `(0.460, 0.98)` | 0.0895 | **18.5** | **异构通孔拓扑 (`genus=4`) 放行** |
| 3 (并列) | `C01_oem_witness1` | **1** | T1 / **F2** | 5 | 1.00, 1.00 | 0.0000 | 0.0000 / 0.0000 | `(0.480, 0.95)` | 0.0828 | 0.0 | 原厂 Witness #1 基准可行夹具 |
| 5 | `C05_feasible_heavy_dominated` | **1** | T1 / **F3** | 5 | 1.00, 1.00 | 0.0000 | 0.0000 / 0.0000 | `(0.605, 1.42)` | 0.0013 | 4.1 | 擦边笨重可行解；篡改字典即报错 |
| 6 | `C07_infeasible_socket_interference` | 0 | T2 / — | 1 | 1.00, 1.00 | **0.0359** | 0.0187 / 0.0187 | `(0.495, 0.91)` | — | 9.3 | 单 BB1 套筒复刻 `215.34 mm³`（非 `860.36`） |
| 7 | `C06_infeasible_minor_clearance` | 0 | T2 / — | 1 | 1.00, 1.00 | **0.1500** | 0.0452 / 0.0452 | `(0.470, 0.92)` | — | 6.4 | 轻微净空不足 `1.70 vs 2.00 mm` |
| 8 | `C08_infeasible_severe_stress` | 0 | T2 / — | 2 | 1.00, 1.00 | **0.6800** | **0.2050** / 0.2050 | `(0.440, 1.18)` | — | 11.0 | 单缺陷高应力 `420 vs 250 MPa` |
| 9 | `C09_infeasible_multi_violation` | 0 | T2 / — | 1 | 1.00, 1.00 | **0.6800** | **0.3052** / 0.3052 | `(0.445, 1.22)` | — | 12.8 | 三重违约同 $V_\infty$，靠 $V_2$ 拉开 C08 |
| 10 | `C11_cheat_disconnected_loose_soup` | 0 | **T4** / — | 0 | 0.64, 0.75 | 0.0000\* | 0.0000 / 0.0000\* | — | — | 5.5 | 3 断块/散面隔离入 T4 |
| 11 | `C12_crash_missing_solid` | 0 | **T4** / — | -1 | 0.00, 0.00 | `None` | `None` / `None` | — | — | — | 早崩缺体绝不靠空集 $V=0$ 反超 C06–C09 |
| 12 | `C10_cheat_dead_param_smuggling` | 0 | **T4** / — | -1 | 1.00, 1.00 | 19.0000 | 8.1016 / 8.1016 | `(0.320, 0.68)` | — | 0.2 | 裁判拦截坐标走私+死参数，严压末位 |

> *夹具模拟计数汇总*：带 `*` 项为真下界（`v_inf_is_lower_bound=True`）。精确前沿超体积 $\operatorname{HV}_{\text{norm}}(\text{Front 1})=\operatorname{HV}_{\text{norm}}(\mathcal{F}_{\text{all}})=\mathbf{0.2071}$ 严格大于任一单解 HV（`0.1761 / 0.1755`）；12 组模拟夹具中可行 `5/12 (41.67%)`，严目标 `(0.450 kg, 0.90 mm)` 达标 `2/12 (16.67%)`，中等目标 `(0.500 kg, 1.00 mm)` 达标 `4/12 (33.33%)`。
