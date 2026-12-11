# VehicleCAD-Bench V5 · 跨题型事前数学难度标尺理论、不变性证明与盲审终版闭环底账（L3-FormulaDesign · Round 3 终版）

> **实现模块**：[v5_difficulty_scorer.py](v5_difficulty_scorer.py)
> **单元测试**：[test_v5_difficulty_scorer.py](test_v5_difficulty_scorer.py)（**41/41 pytest 全绿**，含 `build123d-venv-0.13.0` 实时零落盘双键 `(study, task_id)` 公开 token 重建复验与全部 Astra Round-1 / Round-2 反例回归）
> **实测数值误差边界**：SI 单位缩放最大漂移 **`3.553e-15`**，SO(3) 刚体变换最大漂移 **`2.487e-14`**，Exp 2/4 私有阈值扰动（10× `invariant_tol_mm` 与 `deltas`）误差 **`0.0`**。
> **事前隔离与诚实声明（撤回一刀切“0% 私有阈值”表述）**：0% 模型评测结果泄露（已通过静态 AST 零泄露守卫）、0% 作者见证件依赖；**不再作跨全数据集的一刀切“0% 私有裁判阈值”宣称**——以下 §1.1 逐数据集显式披露 `provenance_tier` 与 `private_field_dependency`（其中历史 V4 16 题底账明确依赖 V4 私有 `nominal_gaps` 与 `eco_states`，而 Exp 2/4 与 V5 公开契约经扰动测试验证零私有阈值依赖）。

---

## 1. 设计原则与逐数据集来源/私有依赖矩阵（P0-2 终版）

彻底吸收 `ASTRA_MATH_DIFFICULTY_REVIEW.md`（§§1–5）与独立法医审计 `ASTRA_DIFFICULTY_AUDIT.md`（Round 1–2，含 §5 终审项）的全部发现，V5 事前数学难度标尺由**恰好 3 个无量纲物理/几何/信息论坐标**与 **Astra §2 离散结构设计等级 $G(T)\in\{1,2,3,4\}$** 构成：

$$\mathbf{D}(T) = \big(D_{\text{struct}}(T),\; D_{\text{tight}}(T),\; D_{\text{deriv}}(T)\big) \in \mathbb{R}_{\ge 0}^3, \qquad G(T) \in \{1, 2, 3, 4\}$$

并定义**零 outcome 拟合权重**的事前等权信息量和（1:1:1 无监督先验；主分析以三维向量 $\mathbf{D}(T)$ 与等级 $G(T)$ 为第一类对象）：

$$D_{\text{v5}}(T) = D_{\text{struct}}(T) + D_{\text{tight}}(T) + D_{\text{deriv}}(T)$$

### 1.1 逐数据集来源分层与私有字段依赖矩阵（强制写入每条评分记录）

| 数据集 / 入口 | `provenance_tier` | `private_field_dependency` | `contract_geometry_status` | 透明边界说明 |
|---|---|---|---|---|
| **Exp 2 / Exp 4 历史北汽与半开放题**（29 条 study-task 记录） | `curated_historical_public_annotation` | `none_verified_by_perturbation` | `public_manifest_bbox_and_curated_family_annotation` / `public_brief_analytic_spec` | 边界盒/对称面/参数名源自公开 `manifest_24_registry.json` 与公开简报；拓扑类 `_FAMILY_TOPO_CLASS`、HPDC 宏肋耦合与基准公差常量 `0.25 mm` 属**人工整理的冻结历史公开标注**（未经独立双盲编码）；对 `canonical_eco_specs.json` 私有 `invariant_tol_mm` 与 `deltas` 施以 10× 扰动后全 29 题 $\Delta D = \mathbf{0.0}$ |
| **V4 16 题历史 Pilot**（`score_v4_16tasks()`） | `v4_frozen_contract_with_private_judge_bounds` | `legacy_v4_private_nominal_gaps_and_eco_states` | `frozen_v4_historical_record` | **显式披露私有依赖**：上游 `difficulty_features_16tasks.json` 由 `build_v4_16ladder_bank.py` / `cad_harness/difficulty_metric.py` 生成，其标称间隙 $R_g$ 与 ECO 职责态存储在 V4 `private/` 目录中（扰动 V4 私有间隙会改变 $R_g$ 与 $D_{\text{v5}}$）；该入口仅作历史 V4 参照，**不宣称 public-only** |
| **V5 契约规范（16 格阶梯 + 5 实车样例）**（`score_v5_contract_suite()`） | `public_contract_spec` | `none` | `authored_contract_demonstration` | 强校验 `task_spec_contract.json` 四题族、`L1–L4` 非空文本、`V5_T1` 斜基准+ECO 强制呼出以及 `sample_specs` 有效 `eco_parameters` / `gauge_and_load_requirements`（缺项或 `null` 直接抛 `ValueError`，绝不伪造回退驱动）；演示碰撞盒/走廊显式标注为作者构造演示 |
| **直接契约调用**（`score_contract(contract)`） | `public_contract_spec`（默认） | `none` | `direct_contract_geometry` | 由调用方直接传入规范化物理契约 `V5TaskContract` |

---

## 2. 三大正交无量纲轴与 Round-3 数学根治算子

### 2.1 轴 1：$D_{\text{struct}}(T)$ — 结构耦合与变更传播复杂度

1. **规范物理拉回与活跃参数过滤**：
   经拉回矩阵 $M$ 将每个注册职责态 $s\in S$ 映射为规范物理干预坐标 $\boldsymbol{\phi}(s) = M p(s)$，令 $\mathcal{I}_{\text{act}} = \bigcup_{s\in S}\{i : |\phi_i(s)| > 10^{-9}\}$ 为在 $S$ 中实际非零激活的物理轴集合。`axis_functional_groups` 严格过滤至 $\mathcal{I}_{\text{act}}$，因此名义单态合同（$q=0$）即使携带未用参数标注也严格输出 $d_{\text{int}}=0,\ a=c=j=0,\ G=1,\ D_{\text{struct}}=0$。

2. **零间隙绝对容差 OBB 合并与严格可靠凸角八叉树 `contains_ball`（闭环 P0-4.2）**：
   - **单凸体精确充要条件**：对单个凸原语 $K$（`OrientedBox3D` 或 `CylinderCorridor3D`），$B(c, r)\subseteq K \iff \operatorname{sd}_K(c)\le -r$。`V5_T2_L4` 圆柱走廊在探针点处认证半径严格等于解析径向余量 **`3.783630 mm`**。
   - **零间隙绝对容差贴合 OBB 合并（`_try_coalesce_two_obbs`）**：两 OBB 仅在同时满足以下严格条件时合并：
     1. 轴向对齐 $|\mathbf{u}_i\cdot \mathbf{v}_{\pi(i)}| \ge 1 - 10^{-12}$ 且 8 个角点最大旋转偏移 $\le 10^{-12}$（绝对值，杜绝 `1e-9` 放过 $-0.00004\text{ rad}$ 偏转楔缝）；
     2. 横向中心与半宽匹配误差 $\le 10^{-12}$（**绝对容差**，绝不随盒宽放大）；
     3. 接缝轴严格满足 $b_{\text{lo}} \le a_{\text{hi}}$（**零正间隙容差**，杜绝 $10^{-5}$ 间隙在 $10^7$ 宽盒上被尺度容差桥接）。
   - **严格可靠凸角八叉树包含证明（`ExclusionFieldUnion.contains_ball`）**：
     1. 首先在原始未合并原语集上检验球心 $\min_i \operatorname{sd}_{K_i}(c) \le 0$（任意微小缝隙若穿过球心即刻返回 `False`）；
     2. 快路径：若合并后存在单个凸原语满足 $\operatorname{sd}_{K_i}(c) \le -r$，直接返回 `True`；
     3. 否则在以 `frame_axes` 为基底的局部坐标系中，对与球 $B(c, r)$ 相交的立方体队列执行八叉树细分（最大深度 7，节点预算 4096）：一个子立方体 $C$ 获判**已覆盖**当且仅当存在**单个凸原语 $K_i$** 使 $C$ 的全部 8 个顶点满足 $\operatorname{sd}_{K_i}(v)\le 0.0$（由 $K_i$ 凸性严格保证 $C = \operatorname{conv}(v_1,\dots,v_8)\subseteq K_i$，**100% 数学可靠、零假阳性**）；若任何球相交子立方体在预算/深度耗尽时仍未获认证，或球内任一节点中心落于并集之外，严格返回 `False`。

3. **三态联合暴露认证与离散/连续指标**：
   `detect_physical_joint_exposure` 默认分辨尺度 $\varepsilon_{\text{res}} = 10^{-4} L_{\text{char}}$，严格输出三态标签 `CERTIFIED_J1` / `CERTIFIED_J0_NO_JOINT_STATE` / `UNRESOLVED_AT_RESOLUTION`，不把有限分辨未检出冒充为空内部证明。Astra §2 结构位与连续分量保持冻结公式：
   $$a = \mathbf{1}[d_{\text{int}}\ge 1 \land d_{\text{prot}}=1],\quad c = \mathbf{1}[g_{\max}\ge 2 \land d_{\text{prot}}=1],\quad G(T) = \max\big(\{1\}\cup\{2:a=1\}\cup\{3:c=1\}\cup\{4:c=j=1\land q\ge 2\land d_{\text{prot}}=1\}\big)$$
   $$D_{\text{struct}}(T) = (a + c + j) + \frac{1}{2}\log_2(1 + d_{\text{int}}) + \frac{1}{2}\log_2(1 + g_{\text{tot}}) + \frac{1}{2}\log_2(1 + \max(0, q - 1)) + \log_2(|B|) + \frac{1}{2}\log_2(1 + n_{\text{nsl}})$$

---

### 2.2 轴 2：$D_{\text{tight}}(T)$ — 几何/物理可行域挤压度

1. **法向落位精度 $P_g$**、**实体填充 / 质量上限 $V_c$**、**非共线多工况力学挤压 $M_{\text{mech}}$**：
   $$P_g = \max_h [\log_2(w_E(\mathbf{n}_h)/g_h)]_+,\quad U = \min(|E|, V_{\max}, m_{\max}/\rho),\quad V_c = \log_2(|E|/U)$$
   $$\eta_\sigma^* = \max_k \left(\frac{\|\mathbf{F}_k\|}{\sigma_k U^{2/3}}\right)^{1/2},\quad \eta_u^* = \max_k \left(\frac{\|\mathbf{F}_k\|}{E_Y U^{1/3} u_k}\right)^{1/3},\quad M_{\text{mech}} = \mathbf{1}[r_F\ge 1]\big(\log_2(1+r_F)+\log_2(1+\eta_\sigma^*)+\log_2(1+\eta_u^*)\big)$$

2. **带原始上界 $U$ 与对偶下界 $L$ 认证的精确 3D GJK 距离（闭环 P0-4.1）**：
   废弃无对偶界保证的纯交替投影，为 `OrientedBox3D` 与 `CylinderCorridor3D` 实现精确解析 Minkowski 支撑函数 $s_A(d) = \arg\max_{x\in A} x\cdot d$，在 Minkowski 差 $A - B$ 上运行**精确 3D GJK**（含线段/三角形/四面体 Voronoi 单纯形最近点更新），全程追踪一对数学证书：
   - **原始可行上界**：$U = \|p_A - p_B\|$（$p_A\in A,\ p_B\in B$ 为单纯形凸组合或闭式投影点）；
   - **对偶分离超平面下界**：$L = \max\big(0,\; (s_A(-\hat{w}) - s_B(\hat{w}))\cdot \hat{w}\big)$，其中 $\hat{w} = (p_A - p_B)/U$（由支撑函数定义对任意 $x\in A-B$ 严格成立 $\|x\|\ge L$）；
   - **尺度齐次收敛与认证判定**：令 $S_{\text{ref}} = \max(\text{size}(A),\text{size}(B),\|c_A - c_B\|)$（对 SI 缩放严格一次齐次）。若原点落入单纯形或 $U \le 10^{-12} S_{\text{ref}}$，直接返回精确距离 **`0.0`** 与 `CERTIFIED_EXACT`；若 GJK 进入 $U - L \le 10^{-5}\max(S_{\text{ref}}, U)$ 邻域，执行保可行性原始-对偶精化直至 $U - L \le 10^{-14}\max(S_{\text{ref}}, U)$；仅当 $U - L \le 10^{-9}\max(S_{\text{ref}}, U)$ 时标记 `CERTIFIED_EXACT`，否则向上传递 `UNRESOLVED_AT_RESOLUTION` 至 `clearance_certification_status` 与 `geometry_certification_status`（绝不静默返回未认证正上界）。
   - 对 Astra 掠切相交双圆柱反例（$R=0.1,\ [0,100]$，轴 `(1,0,0)` 与 `normalize(1,-0.01,0)`），精确返回 **`dist = 0.0`**（`CERTIFIED_EXACT`），净空挤压项严格给出 $D_{\text{tight}} = \log_2(17) = \mathbf{4.087462841250339}$。
   $$\rho_{\text{clr}}^* = \max_{(f,o,s):\, O_o^{\oplus c_o}(s)\cap E \neq \varnothing} \frac{c_o}{\max(\operatorname{dist}_{\text{GJK}}(M_f(s), O_o(s)),\, c_o/16)},\qquad C_{\text{clr}} = \log_2(1 + \rho_{\text{clr}}^*)$$
   $$D_{\text{tight}}(T) = \log_2(1 + P_g) + V_c + M_{\text{mech}} + C_{\text{clr}}$$

---

### 2.3 轴 3：$D_{\text{deriv}}(T)$ — 公开信息到隐含几何的提取/空间推导复杂度

$$D_{\text{deriv}}(T) = \log_2(1 + k_{\text{oblique}}^{\text{eff}}) + \log_2(1 + k_{\text{hidden}}^{\text{eff}}) + \log_2(1 + k_{\text{curved}}^{\text{eff}}) + \Phi_{\text{synth}}(T) + \frac{1}{2}\log_2(1 + k_{\text{xpart}})$$

- **零世界轴回退 + 无向相似图连通分量主特征向量去重的斜基准计数 $k_{\text{oblique}}$（闭环 P0-4.3）**：
  1. **排列不变 & $SO(3)$-等变去重**：在单位法向集上构造无向图，当且仅当 $|\mathbf{n}_i\cdot \mathbf{n}_j| \ge 1 - 10^{-6}$ 时连边；对每个连通分量 $C$ 计算散布矩阵 $S_C = \sum_{\mathbf{n}\in C} \mathbf{n}\mathbf{n}^\top$ 的最大特征值单位特征向量作为规范无向代表 $\mathbf{u}_C$（完全消除顺序依赖的贪心去重，且在旋转 $R$ 下严格满足 $\mathbf{u}_{RC} = \pm R\mathbf{u}_C$）。
  2. **零世界轴回退的全局最优标架搜索**：若 $|U|\le 1$ 则 $k_{\text{oblique}} = 0$；否则**仅**从所有非共线有序对 $(\mathbf{u}_i, \mathbf{u}_j)$ 经 Gram-Schmidt 构造候选正交标架 $F = \{\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3\}$（绝不引入世界坐标轴回退！），并采用**线性角正弦判据** $\sin\theta(\mathbf{n}, F) = \sqrt{\max(0, 1 - \max_m (\mathbf{n}\cdot \mathbf{e}_m)^2)} > 10^{-4}$（解决余弦二次误差在 `0.008 rad` 处失效问题），取全局最小值：
     $$k_{\text{oblique}} = \min_{F\in\mathcal{F}_{\text{pair}}(U)} \left|\left\{\mathbf{u}\in U : \min_{m\in\{1,2,3\}} \sqrt{\max\big(0, 1 - (\mathbf{u}\cdot\mathbf{e}_m)^2\big)} > 10^{-4}\right\}\right|$$
     由此严格保证对任意 $SO(3)$ 旋转（包括 `[0, pi/2 - 0.008]` 经 `rotvec(0.5, 0.6, 0.1)` 旋转）与任意近共线法向排列（如 `[0, pi/2, 0.6, 0.601, 0.602]` 全排列）100% 精确不变。

---

## 3. 不变性、单调性与 Astra Round 1–2 全部反例回归总表

> **边界限定声明**：下列不变性与单调性结论严格限定于所声明并实测验证的变换类与分辨尺度（$\varepsilon_{\text{res}}=10^{-4}$，GJK 对偶间隙认证容差 $10^{-9}$）。

| 性质 / 审计项 | 严格表述与限定范围 | 实测验证结果（41/41 `pytest`） |
|---|---|---|
| **SI 单位缩放不变性** | 6 组独立/复合缩放 $(s_L, s_F, s_M)$（$\text{mm}\leftrightarrow\text{m}$、$\text{N}\leftrightarrow\text{kN}$、$\text{kg}\leftrightarrow\text{g}$） | 最大漂移 **`3.553e-15`**（`< 1e-12`），$G,j$ 精确相等 |
| **$SO(3)\ltimes\mathbb{R}^3$ 刚体不变性** | 随机旋转+平移（含 OBB、圆柱走廊、斜基准与联合拉回） | 最大漂移 **`2.487e-14`**（`< 1e-12`），$G,j,k_{\text{oblique}}$ 精确相等 |
| **精确 3D GJK + 原始-对偶证书（Round-2 P0-4.1）** | 掠切相交双圆柱（$R=0.1,[0,100]$）+ 重叠盒 `[-1,1]^3` vs `[0.21,0.29]^3` | 均返回精确 **`0.0`**、`CERTIFIED_EXACT`；双圆柱净空 $D_{\text{tight}} = \log_2(17) = \mathbf{4.087462841250339}$（误差 `< 1e-12`） |
| **零间隙绝对合并 + 凸角八叉树（Round-2 P0-4.2）** | 偏转 $-0.00004\text{ rad}$ 楔缝盒、$10^7$ 宽盒上的 $10^{-5}$ 缝隙、`[0.09, 0.10]` 缝隙 vs 真贴合切分 | 全部 3 个缝隙/偏转反例严格返回 `False`；真贴合切分返回 `True`；`T2 L4` 半径严格 **`3.783630 mm`** |
| **连通分量去重 + 零世界轴斜基准（Round-2 P0-4.3）** | `[0, pi/2 - 0.008]` 经 `rotvec(0.5,0.6,0.1)` 旋转；`[0, pi/2, 0.6, 0.601, 0.602]` 23 种排列；`(x,y,x+y)` 全 6 排列 | 旋转前后同为 $k_{\text{oblique}}=1$（零漂移）；近共线聚类与全排列结果 100% 一致 |
| **三态联合暴露与休眠参数隔离（P0-4.2 / P0-4.4）** | Astra 小盒（$r=0.05$）默认/粗分辨三态；名义态携带未用参数 | 默认获证 `CERTIFIED_J1`，粗分辨诚实报 `UNRESOLVED_AT_RESOLUTION`；休眠参数 $G=1, D_{\text{struct}}=0$ |
| **弱单调不减性** | 收紧任一约束各轴与 $D_{\text{v5}}$ 弱单调不减（允许非主导/钳位平台）；收紧主导活跃约束时严格递增 | 全部主导收紧单测严格递增，远程无关障碍与冗余约束零漂移 |
| **V5 源契约严格值与呼出校验（Round-2 P0-3）** | `{}`、缺题族/档位、JSON `null` `minimum_3d_gate`/`L1`、剥离斜基准/ECO 呼出、清空 `T1` 样例 `eco_parameters`/`gauge_and_load_requirements` | 全部精准抛出 `ValueError`（绝不伪造回退驱动） |
| **Exp 2/4 私有阈值扰动隔离（P0-2）** | 10× 扰动 `canonical_eco_specs.json` 全部 `invariant_tol_mm` 与 `deltas` | 全 29 条 Exp 2/4 记录 $\Delta D = \mathbf{0.0}$；V4 私有依赖在元数据中如实披露 |

---

## 4. P0-1 双键 `(study, task_id)` 29/29 历史公开输入 Token 与 SHA-256 实跑复验

使用 `reconstruct_historical_public_inputs_live()` 在由 `CAD_HARNESS_PYTHON` 指定的建造环境中按双键 `(study, task_id)` 于内存重建（**零落盘**，验证 `_in_memory_never_written` 不存在）全部 **29/29** 条历史研究任务记录（14 Exp 4 + 15 Exp 2），与内嵌 `CONSTRUCTOR_RECONSTRUCTED_PUBLIC_TOKENS_BY_STUDY` 达到 **29/29 SHA-256 逐位一致**，精确区分 Exp 4 与 Exp 2 的分层元数据差异：

| `(study, task_id)` | `task_md` | `task_meta.json` | 公开文本资产 | 完整公开 Token | 实时重建 `public_content_sha256` 前 16 位 | 说明 |
|---|---:|---:|---:|---:|---|---|
| `('exp4', 'S1_B31__Part_028')` | 1,714 | 482 | 1,529 | **3,725** | `9fa281fe9ece8f70` | Astra 锚点 1（精确一致） |
| `('exp4', 'S1_C71KB__G_5')` | 2,634 | 487 | 2,991 | **6,112** | **`a825a256f2c34d04`** | Exp 4 Low 分层（Astra 精确匹配） |
| `('exp2', 'S1_C71KB__G_5')` | 2,634 | 487 | 2,991 | **6,112** | **`5194bb0c12d80565`** | Exp 2 Medium 分层（Astra 精确匹配） |
| `('exp4', 'S1_C71KB__G_130')` | 1,842 | 454 | 1,732 | **4,028** | **`e3a4b371e6cd790c`** | Exp 4 Medium 分层（Astra 精确匹配） |
| `('exp2', 'S1_C71KB__G_130')` | 1,842 | 454 | 1,732 | **4,028** | **`deffe75c0b7e53cf`** | Exp 2 High 分层（Astra 精确匹配） |
| `('exp4', 'S3_C71KB__G_5')` | 470 | 493 | 1,345 | **2,308** | `e295e5fa5af4e5f5` | Astra 锚点 3（精确一致） |
| `('exp4', 'S2_COOLANT_BRIDGE_BRACKET')` | 510 | 171 | 0 | **681** | `c4ab1c8845f9582a` | Astra 锚点 4（精确一致） |

---

## 5. V5 16 格契约阶梯与旧 `V4_T1` vs 新 `V5_T1` 事前诊断总表

### 5.1 V5 16 格契约阶梯（全 4 族 $D_{\text{v5}}$ 严格递增；`V5_T1` 忠实反映真实 L1 单标量 ECO，报告 $G=[2,2,3,4]$）

| 题族 | 档位 | 任务 ID | $(a,c,j)$ | $G$ | $D_{\text{struct}}$ | $D_{\text{tight}}$ | $D_{\text{deriv}}$ | **$D_{\text{v5}}$** | 联合认证态 / $r_{\text{cert}}$ (mm) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| `V5_T1` | L1 | `V5_T1_L1_OBLIQUE_SOLID` | 1,0,0 | **2** | 2.0000 | 3.1699 | 1.0000 | **6.1699** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T1` | L2 | `V5_T1_L2_LOCAL_OBLIQUE_SECTION` | 1,0,0 | **2** | 2.0000 | 3.2835 | 2.0000 | **7.2835** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T1` | L3 | `V5_T1_L3_PROPAGATED_OBLIQUE` | 1,1,0 | 3 | 3.2925 | 4.8583 | 2.0000 | **10.1507** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T1` | L4 | `V5_T1_L4_JOINT_OBLIQUE_BRIDGE` | 1,1,1 | 4 | 5.2925 | 4.8583 | 2.5850 | **12.7357** | `CERTIFIED_J1` (`2.873027`) |
| `V5_T2` | L1 | `V5_T2_L1_CURVED_SEATING` | 0,0,0 | 1 | 0.0000 | 3.2341 | 2.5850 | **5.8191** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T2` | L2 | `V5_T2_L2_LOCAL_POSE_AVOIDANCE` | 1,0,0 | 2 | 2.0000 | 3.2341 | 2.9069 | **8.1410** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T2` | L3 | `V5_T2_L3_MULTIFLANGE_WRENCH_SWEEP` | 1,1,0 | 3 | 3.2925 | 6.4650 | 3.8074 | **13.5649** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T2` | L4 | `V5_T2_L4_DUAL_CURVED_JOINT_SQUEEZE` | 1,1,1 | 4 | 5.4534 | 6.4650 | 3.8074 | **15.7258** | `CERTIFIED_J1` (**`3.783630`**) |
| `V5_T3` | L1 | `V5_T3_L1_DUAL_SOLID_NONSHARED_LOCK` | 0,0,0 | 1 | 1.7925 | 3.3912 | 1.2925 | **6.4762** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T3` | L2 | `V5_T3_L2_ROTATED_SEAM_FLUSH` | 1,0,0 | 2 | 3.7925 | 3.3912 | 2.2925 | **9.4762** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T3` | L3 | `V5_T3_L3_COUPLED_LAP_REDISTRIB` | 1,1,0 | 3 | 5.2925 | 3.3912 | 3.1699 | **11.8536** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T3` | L4 | `V5_T3_L4_DUAL_AXIS_COUPLED_JOINT` | 1,1,1 | 4 | 7.0850 | 3.3912 | 3.3774 | **13.8536** | `CERTIFIED_J1` (`7.370840`) |
| `V5_T4` | L1 | `V5_T4_L1_PACKAGED_DUALLOAD` | 0,0,0 | 1 | 0.0000 | 6.6801 | 2.5850 | **9.2650** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T4` | L2 | `V5_T4_L2_LOCAL_RIB_AVOIDANCE` | 1,0,0 | 2 | 2.0000 | 6.6801 | 2.5850 | **11.2650** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T4` | L3 | `V5_T4_L3_MASS_STIFFNESS_COMPETITION` | 1,1,0 | 3 | 3.2925 | 6.6801 | 3.6439 | **13.6164** | `CERTIFIED_J0_NO_JOINT_STATE` |
| `V5_T4` | L4 | `V5_T4_L4_JOINT_MASS_CORRIDOR_FEA` | 1,1,1 | 4 | 5.2925 | 6.6801 | 3.6439 | **15.6164** | `CERTIFIED_J1` (`3.166667`) |

### 5.2 旧 `V4_T1` vs 新 `V5_T1` 事前信息供给对照

| 档位 | 旧 `V4_T1` $G$ / $D_{\text{deriv}}$ / $D_{\text{v5}}$ | 新 `V5_T1` $G$ / $D_{\text{deriv}}$ / $D_{\text{v5}}$ | $\Delta D_{\text{deriv}}$ | $\Delta D_{\text{v5}}$ |
|---:|---|---|---:|---:|
| L1 | `G=1` / `0.0000` / `3.1549` | `G=2` / `1.0000` / `6.1699` | **+1.0000** | **+3.0150** |
| L2 | `G=2` / `0.0000` / `5.1549` | `G=2` / `2.0000` / `7.2835` | **+2.0000** | **+2.1286** |
| L3 | `G=3` / `0.0000` / `7.9735` | `G=3` / `2.0000` / `10.1507` | **+2.0000** | **+2.1773** |
| L4 | `G=4` / `0.0000` / `10.5939` | `G=4` / `2.5850` / `12.7357` | **+2.5850** | **+2.1418** |
