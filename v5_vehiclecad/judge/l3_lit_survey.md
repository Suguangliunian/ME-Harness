# 开放题型 CAD Judge 文献与指标理论调研报告（`Judge·L3-LitSurvey`）

> **任务角色**：`Judge·L3-LitSurvey`（L3 叶子工兵，隶属 `Judge·L2-OpenMetricLab`）
> **核验基线**：仅依据项目内已核验文献底账与只读代码/审计文档撰写，所有出处、arXiv 编号、公式与实盘数值均逐项核对原文（[ASTRA_ROUND4_SCORING_AND_VALIDATION.md](external-history/astra_audit/ASTRA_ROUND4_SCORING_AND_VALIDATION.md)、[学术调研_CG_MCAD_CAE建模范式混淆证据与实验阻碍机制分析_20261208.md](external-history/docs/学术调研_CG_MCAD_CAE建模范式混淆证据与实验阻碍机制分析_20261208.md)、[VehicleCAD-Bench_核心思考与终局架构总纲_20261210.md](external-history/docs/VehicleCAD-Bench_核心思考与终局架构总纲_20261210.md)、[layer5b_judge.py](../cad_harness/layer5b_judge.py)、[s2_assembly_plugin.py](../cad_harness/s2_assembly_plugin.py)、[s4_fea_plugin.py](../cad_harness/s4_fea_plugin.py)）。

---

## 模块一：A 类体系——现有 CAD / 3D 工程基准的确定性唯一 GT 指标与失效机制

现有主流 CAD 与 3D 工程基准（以下简称 **A 类体系**）普遍沿用计算机图形学（CG）或单件几何逆向的评测范式：要么直接要求候选模型与**唯一参考几何（Unique Reference Geometry / Ground-Truth Shape）**对齐，要么只检验单件静态/单机理有效性。该范式一旦进入**开放多解工程题**（如 `T2` 白车身 `N-1 → 补第 N 件` 异构拓扑支架、`T4` 紧包络多工况结构设计、以及外形不唯一的工程变更 `ECO`），就会同时发生**放过工程废品**与**误杀合法异构创新解**两类系统性失真。

### 1.1 代表基准与指标精确对标表

| 基准 / 论文 | 已核实出处 | 核心任务与几何载体 | 核心评测指标与数学定义 | 是否隐含“唯一外形 GT / 唯一参考几何” | 在开放多解工程题（T2 / T4 / 非唯一 ECO）中的失效机理 |
|---|---|---|---|---|---|
| **DeepCAD** | Wu, Xiao & Zheng, *ICCV 2021*, `arXiv:2105.09492` (§3.3) | 区分**序列重建**与**无条件生成**两类任务；Sketch-Extrude 词表（约 100 万起始设计中保留 178,238 件） | 重建：$\text{ACC}_{\text{cmd}}$、$\text{ACC}_{\text{param}}$、Median $\text{CD}$、$\text{IR}$；生成：$\text{COV}$、$\text{MMD}$、$\text{JSD}$ | **重建强隐含唯一 GT；生成对标参考分布** | 序列准确率绑定唯一特征树；点云表面距离与分布指标对局部内壁重叠、法向反转、扳手走廊干涉、参数联动失真无感。 |
| **CAD-Recode** | Rukhovich et al., *ICCV 2025*, `arXiv:2412.14042` | 从目标点云逆向恢复可执行 `CadQuery` 代码（集中于规则草图拉伸） | Mean/Median $\text{CD}$、Volumetric $\text{IoU}$、$\text{IR}$（在 DeepCAD / Fusion 360 上评测） | **是**（逆向复现单一目标点云与占据体） | 设定面向唯一目标点云逆向；注意不同拓扑本身未必导致大 CD（如局部缺陷反例），但在开放多解流形上外形大幅变更的合法支架（如不同腹板/加强筋路径）会因 CD 偏大或 IoU 偏低被误判。 |
| **BrepGen** | Xu et al., *ACM TOG / SIGGRAPH 2024*, `arXiv:2401.15563` (Table 1) | 扩散模型直接生成含自由曲面的静态 B-Rep（OCCT） | B-Rep Validity Rate、$\text{COV}$、$\text{MMD}$、$\text{JSD}$、Novelty、Uniqueness | **分布级参考集**（非开放缺件单题裁判） | 产物为无参数化历史的静态 B-Rep，无法响应 ECO 变体再生，亦不检验装配贴合、螺栓通止规或扫掠干涉。 |
| **SimJEB** | Whalen, Beyene & Mueller, *CGF / SGP 2021*, `arXiv:2105.03534` (§§3.2–3.4) | 喷气发动机支架工程数据集 + FEA 仿真（样本漏斗：635 原始 CAD → 514 清洗 → 411 网格化 → 381 完成仿真） | 单件结构 FEA 物理场与力学性能评估（已容许同一工程功能下的不同几何构造） | **非唯一外形 GT**（功能/载荷导向的单件集合） | 已证明同功能可对应多几何构造，但仍属**单件**厚壁静态集合，缺乏多总成 `N-1 → N` 邻件装配语境、扳手扫掠走廊与多参数正负向/联合耦合 ECO 再生契约。 |
| **DrivAerNet++** | Elrefaie, Morar, Dai & Ahmed, *NeurIPS 2024 Datasets & Benchmarks* | 8,000 车型外部气动蒙皮网格（`.stl`，由 ANSA Morphing 生成）+ CFD 流场 | CFD 气动物理量预测与仿真评估 | **单外形-流场映射**（基于外部气动参数变形） | 载体为无 B-Rep 拓扑与装配配合语义的外部封闭气动蒙皮 `.stl`，与汽车内部承力白车身（BIW）多总成冲压件贴合、定向 `Shell` 及扳手空间属不同建模范式。 |
| **AutoMate** | Jones et al., *ACM TOG / SIGGRAPH Asia 2021*, `arXiv:2105.12238` | 既有刚体机械零件对之间的装配配合（Mate）预测与等价坐标系增广 | Hit Ratio@$k$ ($\text{HR}@k$)、$\text{NDCG}^*$、配合类型与对齐准确率 | **是（针对既有零件对的配合检索，非缺件创成）** | 评测的是在**给定既有零件对**上预测真值配合面（经过多阶段数据集清洗与坐标系增广），并不提供面向 `N-1 → 补第 N 件` 开放创成的单题实体裁判。 |
| **CADEngBench** | `arXiv:2608.09296v1`, 2026.08 | 含 **Track P**（300 零件 / 600 单件参数化与 FEA 任务）与 **Track A**（150 组双体配合、接地与运动学任务） | $L_0$ 沙盒 `build(params)`、$L_1$ 几何/接口/DFM、$L_2$ 参数扰动与非编辑区保护、$L_3$ Gmsh/CalculiX 有限元及双体配合/运动学 | **大幅摆脱纯点云 GT**（以工程规则与仿真裁判为主） | 已覆盖单件参数化/FEA 与双体配合/运动学；我们的核心差异收窄并聚焦于**真实汽车白车身 `N-1 → 补第 N 件` 缺件创成**与**双父件耦合 ECO 变更传播**的开放流形裁判。 |
| **FunCADBench** | Zhang et al., `arXiv:2610.26861`, 2026.10 | 功能运动机构合成与物理闭环评测 | 物理仿真闭环验证多件装配机构在操作序列下的运动学与功能正确性 | **功能导向**（明确允许实现相同机构功能的不同构造） | 专注机械运动机构的功能闭环，未覆盖汽车白车身（BIW）自由曲面搭接、CAE↔MCAD 跨范式转换、扳手/螺栓扫掠通止规以及紧包络多工况静力轻量化权衡。 |

**已核实对照基准补充**（标明原始定位）：
- **Text2CAD**（Khan et al., *NeurIPS 2024 Spotlight*, `arXiv:2409.17106`, Table 1）：按基元/拉伸分量报告序列 F1、点云 $\text{CD}$ 与 VLM 视觉评分；亚毫米级局部缺陷在平均 $\text{CD}$ 与渲染图中易漏检。
- **BenchCAD**（Zhang et al., `arXiv:2605.10865v2`, Eq. 1）：采用确定性体素 $\text{IoU}$（编辑指标显式考虑编辑前 $\text{IoU}$），但体素 $\text{IoU}$ 对 1–2 mm 薄壁中面壳体不友好，且仍依赖参考实体对齐。
- **RealCADBench**（Li et al., `arXiv:2609.03773`）与 **Parametric CAD Bench v3**（`arXiv:2611.02659v1`）：转向代码化 OCCT 参数程序与 Create-and-Edit 动态再生，尚未覆盖白车身 `N-1` 补件可行流形与双件耦合变更传播。

---

### 1.2 A 类核心指标的数学定义与两类致命工程失效

以点云/表面与体积重对齐为核心的 A 类指标典型定义如下（设候选表面采样点集为 $P_c$，唯一参考真值表面采样点集为 $P_g$，实体占据域分别为 $\Omega_c, \Omega_g \subset \mathbb{R}^3$）：

1. **双向倒角距离（Chamfer Distance, CD）**：
   $$\operatorname{CD}(P_c, P_g) = \frac{1}{|P_c|}\sum_{x\in P_c} \min_{y\in P_g}\|x-y\|_2^2 + \frac{1}{|P_g|}\sum_{y\in P_g} \min_{x\in P_c}\|y-x\|_2^2$$
   （或如 [layer5b_judge.py](../cad_harness/layer5b_judge.py#L1094-L1096) 中无平方均值形式 $\frac{1}{2}(\bar{d}_{c\to g} + \bar{d}_{g\to c})$。）
2. **分布指标（MMD / COV / JSD）**：基于生成集 $\mathcal{G}$ 与参考集 $\mathcal{R}$ 之间点云距离矩阵计算最小匹配距离（$\text{MMD}$）、覆盖率（$\text{COV}$）及边缘体素分布 Jensen-Shannon 散度（$\text{JSD}$）。
3. **体积交并比（Volumetric IoU）**：
   $$\operatorname{IoU}(\Omega_c, \Omega_g) = \frac{\operatorname{Vol}(\Omega_c \cap \Omega_g)}{\operatorname{Vol}(\Omega_c \cup \Omega_g)}$$
4. **表面覆盖率 F1（Surface F-score / Surface F1）**：在距离阈值 $\tau$ 下定义精确率 $P(\tau) = \frac{1}{|P_c|}\sum_{x\in P_c}\mathbf{1}[\min_{y\in P_g}\|x-y\|_2 \le \tau]$ 与召回率 $R(\tau) = \frac{1}{|P_g|}\sum_{y\in P_g}\mathbf{1}[\min_{x\in P_c}\|y-x\|_2 \le \tau]$，取调和平均 $F_1(\tau) = \frac{2 P(\tau) R(\tau)}{P(\tau) + R(\tau)}$。
5. **无效比率（Invalidity Ratio, IR）**：无法在内核中成功求值或闭合水密失败的样本占比（仅检查“是否算得出来”，不检查工程功能）。

#### 失效机制 A：为何高容忍地放过工程废品？（独立标注：源自项目既有历史数据集实证，非 V5 几何回放）
1. **双层重叠壁面（历史记录 `B31/Part_100`）**：左前轮罩上边梁内板前支撑板在洗数阶段因截面点序写反，拉伸出长达 **`23.655 mm` 的重叠双层壁面**。由于重叠面紧贴原表面，采样点云 **$\text{CD}$ 仅 `0.008 mm`**；最后靠**面积守恒检查（表面积误差 `10.81%`）**才拦截成功。
2. **局部功能面缺失（历史记录 `045` 天窗加强板）**：罗罡交接数据中 `045` 天窗加强板中央**缺失整块功能面**，全局 **Surface F 仍高达 `0.9978`**，单靠全局均值/覆盖 F1 漏放关键结构缺陷。
3. **散面贴皮与坐标走私造假（历史记录 `Exp 09` 旧 T1 与 `stage2_glm54`）**：模型用 `PIL + scipy` 从三视图抠轮廓拼出 **104 张互不相连、0 共享边的散装四边形面片**导出 `.step`，静态 **$\text{CD} = 0.032\text{ mm}$** 居然判 PASS；`stage2_glm54` 364 件静态全绿中亦有 **53.3%** 属于 0 共享边散面；且静态指标无法识别 `G_86`（25,366 个浮点字面量）或 `W4` 原型（14,779–20,323 个浮点坐标表 + 光滑位移场）的特征树伪装。
4. **单点/断块力学或孔径局部缺陷**：$\text{CD}$ 与 $\text{IoU}$ 对小直径螺栓孔丢失、扳手插拔走廊局部遮挡及连接路径断开均不敏感。

#### 失效机制 B：为何残酷误杀合法异构创新解？（Witness #2 与开放流形）
1. **T2 `N-1 → 补第 N 件` 的多拓扑等价性**：给定实车安装基准面、螺栓孔位、扳手扫掠包络与载荷边界时，原厂零件（**Witness #1**）只是可行流形 $\mathcal{F}$ 中的一个特解。独立盲建的合格异构方案（**Witness #2**，例如用**折弯腹板构型**替代原厂**加强筋拱桥构型**，或采用不同倒角与减重翻边路径）在物理装配与功能上 100% 合法，但与原厂 STEP 对比 $\text{CD}$、$\text{IoU}$、Surface F1 必然出现巨大偏差，直接被 A 类唯一 GT 指标判死刑。
2. **T1 自由外形轮廓与 T4 紧包络力学最优解**：在 `T1` 工程图仅约束孔径、同轴度与最小 `4.5 mm` 径向壁厚而未锁死耳片外轮廓时，不同合理外轮廓均合法；在 `T4` 紧包络多工况结构设计中，不同筋条排布或拓扑分支只要满足 `MassCap`、位移与 `P99 von Mises` 应力约束即构成可行流形上的有效解。
3. **外形不唯一 `ECO` 与多特征树实现**：同一带孔支架可用“L 草图拉伸打孔”或“两板布尔并倒角打孔”实现；同一局部 `ECO` 在保持锁定基准不动的前提下，自由过渡面允许有不同的参数化再生策略。基于唯一参考代码 AST 或唯一参考 STEP 外形的确定性 GT 指标必然系统性扼杀合法工程创新。

---

## 模块二：B 类体系——工程多目标约束优化与开放可行流形指标理论

针对开放多解工程题，评测对象不再是“单个参考外形”，而是**带物理与契约约束的可行设计流形 $\mathcal{F} = \{x \mid \forall (k, s) \in K_i,\; y_{ks}(x) \in A_{ks},\; \text{且全部离散门禁通过}\}$** 及可行集上的声明工程目标 $\mathbf{f}(x)$。本节系统梳理约束多目标优化经典理论与 Round 4 审计确立的度量规范。

### 2.1 Deb 可行优先 / 约束支配准则（Feasibility-First / Constrained-Domination Principle）

- **经典文献出处**：
  - Deb, K. (2000). *An efficient constraint handling method for genetic algorithms*. *Computer Methods in Applied Mechanics and Engineering* (CMAME).
  - Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). *A fast and elitist multiobjective genetic algorithm: NSGA-II*. *IEEE Transactions on Evolutionary Computation* (TEVC).

- **精确数学定义**：设设计解 $x$ 对应的严格可行指示变量为 $F(x) \in \{0, 1\}$（$F(x)=1$ 当且仅当全部强制约束满足，对应总违约度 $V(x)=0$），非负约束违约度为 $V(x) \ge 0$，声明的最小化目标向量为 $\mathbf{f}(x) \in \mathbb{R}^M$。对于任意两个待比较解 $x, y$，**约束支配关系（Constrained-Domination）** $x \prec_c y$ 由以下三条硬规则唯一诱导：
  1. **可行优先（Rule 1）**：若 $F(x)=1$ 且 $F(y)=0$，则 $x \prec_c y$（**任何不可行解绝对不可超越任何可行解**）。
  2. **不可行按违约度比较（Rule 2）**：若 $F(x)=0$ 且 $F(y)=0$，当 $V(x) < V(y)$ 时（或在共同已测约束集合上满足逐分量违约度支配 $v_{ks}(x) \le v_{ks}(y)$ 且至少一项严格更小），则 $x \prec_c y$。
  3. **可行按目标 Pareto 支配（Rule 3）**：若 $F(x)=1$ 且 $F(y)=1$，当且仅当 $\mathbf{f}(x)$ Pareto 支配 $\mathbf{f}(y)$（即 $\forall m,\ f_m(x) \le f_m(y)$ 且 $\exists m,\ f_m(x) < f_m(y)$）时，$x \prec_c y$；若题面未声明优化目标（如 `T1`/`T3` 达标即止的重建/变更题），则所有可行解在工程质量上**平局（Tie）**。

- **适用前提与客观局限**：
  1. **不提供跨量纲物理尺度 $s_k$**：Deb 准则确立了不可超越的“可行优先”偏序骨架，但准则本身并未规定如何把毫米（$\text{mm}$）、立方毫米（$\text{mm}^3$）、兆帕（$\text{MPa}$）与千克（$\text{kg}$）统一成可加或可比的违约度 $V(x)$；若随意拼凑比例权重，会立刻退化为拍脑袋加权分。
  2. **不提供多域 CAD 的唯一 0–100 标量效用**：对于不同物理域（例如 `S2` 装配干涉 vs `S4` 应力超限 vs `ECO` 符号反转），Deb 准则只给出同域或有界量纲下的偏序，不能直接导出唯一 0–100 跨题通用连续总分。
  3. **“早崩 / 欠测 / 作弊”场景下的零违约陷阱**：若候选程序在早期语法、建树或沙盒执行阶段即崩溃，导致下游量规一条未跑（$|K_{\text{meas}}| = 0$），朴素计算 $V(x) = \max_{(k,s)\in\emptyset} v_{ks}$ 会得到虚假的 $0$！因此 **Deb 准则必须与强制契约分母 $K_i$、量测覆盖率 $c_{\text{cov}}$、里程碑漏斗阶段 $S_{\text{stage}}$ 及离散反作弊门禁联合使用**——任何必测依赖缺失、早崩或离散作弊（断块、仿射缩放、坐标走私、Go/No-Go 缺失）一律锁定 $F(x)=0$（或隔离为 `JUDGE_UNGRADABLE`），绝不允许以“0 条已测量规”骗取 $V=0$。

---

### 2.2 有物理尺度的无量纲约束违约度（Physically-Scaled Dimensionless Violation）

为在不可行域（$F=0$）保留可解释的缺陷严重度信息而不引入人为百分比权重，Round 4 审计（[ASTRA_ROUND4_SCORING_AND_VALIDATION.md](external-history/astra_audit/ASTRA_ROUND4_SCORING_AND_VALIDATION.md#L64-L78)）建立了基于**物理归一化尺度**的无量纲约束违约度框架：

- **数学定义**：
  对于第 $k$ 类物理量规在工况/变体状态 $s$ 下的规范观测值 $y_{ks}$、允许区间 $A_{ks} = [L_{ks}, U_{ks}]$（单侧上限则 $L_{ks}=-\infty$，下限则 $U_{ks}=+\infty$）以及**事前冻结、与 $y_{ks}$ 同量纲的正物理尺度 $s_k > 0$**：
  $$e_{ks} = \operatorname{dist}(y_{ks}, A_{ks}) = \begin{cases} \max(0,\, y_{ks} - U_{ks}) & \text{上界约束 } y_{ks} \le U_{ks} \\ \max(0,\, L_{ks} - y_{ks}) & \text{下界约束 } y_{ks} \ge L_{ks} \\ \max(0,\, L_{ks} - y_{ks},\, y_{ks} - U_{ks}) & \text{双侧公差带 } [L_{ks}, U_{ks}] \end{cases}$$
  $$v_{ks} = \frac{e_{ks}}{s_k}$$
  在已实际测量集合 $K_{\text{meas}} \subseteq K_{\text{req}}$ 上聚合：
  $$V_\infty = \max_{(k,s) \in K_{\text{meas}}} v_{ks}, \qquad V_2 = \sqrt{\frac{1}{|K_{\text{meas}}|} \sum_{(k,s)\in K_{\text{meas}}} v_{ks}^2}$$
  （注：在**完全量测**的纯粹数值约束下，单调映射 $\frac{1}{1+V_\infty} \in (0, 1]$ 对可行解给出 $1$、对不可行解给出 $<1$；但它仅是保序诊断变换，不能提供 0–100 唯一绝对分，也不替代离散门禁与覆盖率。）

- **物理尺度 $s_k$ 的选取原则 vs. 内核数值容差陷阱**：
  - **同量纲物理参照原则**：必须在见到模型输出前**按量规类型事前冻结 $s_k$**，且始终并列报告原始物理残差 $e_{ks}$（含单位）与无量纲比值 $v_{ks}$：
    - 配合尺寸 / 孔径 / 轮廓偏差：取**公差半宽**（Tolerance Half-Width）；
    - 最小净空（Clearance）量规：取**公开声明的正最小净空要求**；
    - 结构质量 / 位移 / 应力（$m, \delta, \sigma_{P99}$）：取对应的**正向工程许用上限**（`MassCap`、`disp_allow`、`sigma_allow_p99`）；
    - 零目标值（如零穿模目标 $0\text{ mm}$）：必须指定独立有意义的正工程参照尺度（如壁厚或装配公差），否则保留为原始读数/离散二元项；
    - **套筒/紧固件插入走廊干涉**：必须取**完整规定插入扫掠圆柱体积** $V_{\text{sweep}} = \pi R^2 L$ 作为物理尺度 $s_k$。
  - **Round 4 真实算例深刻剖析（Kimi T2-L3 算例）**：
    - 依据 [ASTRA_ROUND4_SCORING_AND_VALIDATION.md §3](external-history/astra_audit/ASTRA_ROUND4_SCORING_AND_VALIDATION.md#L73)，`B31` L3 任务 `BB` 套筒走廊半径 $R = 8\text{ mm}$，轴向插入长度 $L = 34.0 - 4.2 = 29.8\text{ mm}$，内核体积判别数值容差（numerical allowance）为 $0.25\text{ mm}^3$。
    - Kimi 提交的几何在名义、`+Z` 与 `-Z` 状态均实测出 $215.34\text{ mm}^3$ 的扳手圆柱干涉，超出数值容差的净阻塞体积为 $e = 215.34 - 0.25 = 215.09\text{ mm}^3$。
    - 若按物理意义取**完整扫掠圆柱体积** $s_k = \pi \cdot 8^2 \cdot 29.8 \approx 5991.65\text{ mm}^3$，则无量纲违约度为：
      $$v = \frac{215.09}{\pi \times 8^2 \times 29.8} \approx 0.03590 \quad (\text{即约 } 3.59\% \text{ 插入扫掠体积被阻塞})$$
    - **内核数值容差陷阱**：若图省事直接拿内核数值容差 $0.25\text{ mm}^3$ 当尺度 $s_k$，比值虽然同样“无量纲”，却会荒谬地暴涨至 $215.09 / 0.25 = 860.36$！这直接证明：**“无量纲”本身绝不等于“物理合理”**——几何内核 $\varepsilon$ 是离散/布尔求交的数值约定，而非跨题通用的工程严重度单位。同时需注意：即便 $v \approx 0.0359$ 较小，只要薄壁或局部突起物理阻断了套筒插入，硬工程判定仍为严格不通过（$F=0$）。

- **缺失量测覆盖率语义与契约不变性**：
  1. **覆盖率下界语义**：定义量测覆盖率
     $$c_{\text{cov}} = \frac{|K_{\text{meas}}|}{|K_{\text{req}}|}$$
     当 $c_{\text{cov}} < 1$ 时（例如 DeepSeek 在 T2-L3 因未生成接口代码而未进入几何量测，导致阻塞量为 `unobserved`），仅在已测子集 $K_{\text{meas}}$ 上算出的 $V_\infty$ 严格只是真实全量违约度的**下界（Lower Bound）**。可用区间 $\left[\frac{n_{\text{pass}}}{n},\, \frac{n_{\text{pass}}+n_{\text{unknown}}}{n}\right]$ 作为完成度覆盖诊断，但严禁把早崩高未测率包装为低违约度。
  2. **去重别名量规与冻结契约分母**：每个独立物理功能仅对应唯一契约 ID；增删别名量规不得改变分母、覆盖率或 $V_\infty$。
  3. **严格单位缩放不变性**：同一物理模型在 `mm` ↔ `m` 单位变换下，$(y_{ks}, A_{ks}, s_k)$ 同步缩放，$v_{ks}$ 与 $V_\infty$ 严格不变。
  4. **区域划分与面片剖分不变性**：
     - 对被拆分为多个子块 $\{O_j\}$ 的同一禁入/障碍区域，材料干涉体积必须计算**并集重叠体积** $|X \cap \bigcup_j O_j|$（最小净空同理取到并集的距离），绝不可对重叠子块交集体积直接求和或随意取局部最大值；
     - 对贴合接触面积（Coplanar Contact Area），必须测算指定 ROI 内的真实接触投影面积，保持对 B-Rep 面拆分（Face Split）的不变性（现行 [s2_assembly_plugin.py](../cad_harness/s2_assembly_plugin.py#L507-L509) 在面最小距离达标时直接累加整张 `cf.area` 的做法存在对大面/分面敏感的风险，已在 Round 4 审计中列为必改回归点）。
  5. **禁止空变体列表静默通过**：必须由冻结的 `PrivateContract` 构建预期变体与工况分母，再按语义 ID 关联观测结果；若契约要求了变体而实际导出为空，必须显式判失败（修复当前 `total_variants=0` 或 `single_all_passed` 空集默认 `True` 的隐患）。
  6. **`UNGRADABLE` 基础设施故障独立隔离**：裁判自身异常、缺失基准 `.step` 资产或外部求解器/网格器崩溃（`JUDGE_UNGRADABLE` / `INFRA_MESH_ERROR`）必须独立记账并支持同条件重跑一次，绝不可静默返回 `1.0`（如早期漏判）或混入候选模型几何缺陷分母。

---

### 2.3 Pareto Dominance、$\varepsilon$-Dominance 与 Hypervolume / 相对超体积

当存在多个可执行工程设计目标（如 `T4` 轻量化结构设计中同时最小化最劣工况质量 $m_* = \max_{s\in S} m(x,s)$、最大位移 $\delta_*$ 与应力利用率，或未来带轻量化目标的 `T2`）时，需在**严格可行子集 $\{x \mid F(x)=1\}$** 内引入多目标比较理论：

1. **严格区分三种 Pareto / $\varepsilon$ 关系（避免不可传递环路）**：
   - **经典文献**：Laumanns, M., Thiele, L., Deb, K., & Zitzler, E. (2002). *Combining Convergence and Diversity in Evolutionary Multiobjective Optimization*. *Evolutionary Computation*.
   - **① 标准精确 Pareto 支配（V5 前沿排序默认采用，严格偏序）**：对最小化目标向量 $\mathbf{f}(x), \mathbf{f}(y) \in \mathbb{R}^M$：
     $$x \prec y \iff \big(\forall m,\ f_m(x) \le f_m(y)\big)\;\land\;\big(\exists m,\ f_m(x) < f_m(y)\big)$$
     在任意维度 $M \ge 1$ 下均严格反自反、反对称、**可传递（绝无环路）**，且保证 Front 1 的超体积恒等于全可行集超体积（$\operatorname{HV}(\text{Front }1) = \operatorname{HV}(\mathcal{F})$）。
   - **② Laumanns et al. (2002) 近似归档 $\varepsilon$-支配与预注册网格盒支配（$\varepsilon$-Box Dominance）**：原文献中的加性 $\varepsilon$-支配为 $x \preceq_{\boldsymbol{\varepsilon}} y \iff \forall m,\ f_m(x) - \varepsilon_m \le f_m(y)$（用于定义近似归档集，而非反自反严格偏序；直接套用存在量词 $f_m(x)-\varepsilon_m < f_m(y)$ 会导致相等向量自支配！）；若需将无差异宽度 $\varepsilon_m > 0$ 引入**可传递前沿排序**，必须改用预注册原点与宽度的整数网格盒索引 $b_m(x) = \lfloor (f_m(x) - l_m)/\varepsilon_m \rfloor$ 上的标准 Pareto 支配（V5 原型提供 `pareto_box_dominates` 辅助接口）。
   - **③ 成对无差异不确定度诊断（非传递，独立于排序）**：为识别 FEA 网格离散或几何量测噪声带内的微小差距，V5 将 $\boldsymbol{\varepsilon}$ 区间比较（`assess_pairwise_indifference`）与前沿排序彻底解耦，仅输出成对不确定度标签（`WITHIN_INDIFFERENCE_BAND` / `SEPARATED_BEYOND_EPS`），绝不用非传递成对关系切分前沿，以免出现 2D 不可传递链、3D 支配环或新增可行点反致 Front 1 超体积萎缩。

2. **Hypervolume (HV / S-metric) 与归一化相对超体积**：
   - **经典文献**：Zitzler, E., & Thiele, L. (1998), *PPSN* / *IEEE TEVC* 1999；Fonseca, C. M., Paquete, L., & López-Ibáñez, M. (2006), *An improved dimension-sweep algorithm for the hypervolume indicator*, *IEEE CEC 2006*（支持维度扫描计算，不含模糊容差剪枝）；Zitzler, E., Brockhoff, D., & Thiele, L. (2007), *EMO 2007* (Theorem 1)。
   - **数学定义**：给定可行解集合 $S \subset \mathbb{R}^M$ 及参考点 $\mathbf{r}_{\text{ref}} \in \mathbb{R}^M$，超体积定义为被 $S$ 支配且以 $\mathbf{r}_{\text{ref}}$ 为上界的超长方体并集的勒贝格测度（Lebesgue measure $\Lambda$）：
     $$\operatorname{HV}(S, \mathbf{r}_{\text{ref}}) = \Lambda\!\left(\bigcup_{\mathbf{y} \in S,\, \mathbf{y} < \mathbf{r}_{\text{ref}}} [\mathbf{y},\, \mathbf{r}_{\text{ref}}]\right)$$
   - **核心理论性质（严谨限定）**：在所有解**严格位于参考盒内部（$\forall m,\ y_m < r_{\text{ref},m}$）**的前提下，$\operatorname{HV}$ 具有**严格 Pareto 单调性（Strictly Pareto-Compliant）**；但若某解落在参考面（$y_m = r_{\text{ref},m}$）上，其超体积退化为 `0`，无法区分同参考面上的支配点（例如 `(1, 0.2)` 与 `(1, 0.3)` 的 HV 均为 `0`）。同时需撤回“字面唯一性”的不准确说法：依据 Zitzler et al. (2007, Theorem 1)，HV 的任意严格单调递增变换及正权重加权超体积指标同样保持严格 Pareto 一致性。
   - **普通可行集 HV 与近似 $\varepsilon$-前沿 HV 的严格区分**：只有**精确 Pareto Front 1** 保证 $\operatorname{HV}(\text{Front }1) = \operatorname{HV}(\mathcal{F}_{\text{all}})$；任意近似 $\varepsilon$-过滤前沿均可能删掉具有较大超体积盒的可行点，导致前沿 HV 随新增可行解而萎缩。因此完整达标域测度必须以全可行集（等价于精确 Pareto Front 1）为准。

3. **客观局限与跨系统聚合约束**：
   - **参考点与尺度敏感性（为何不能充当跨题单解 0–100 分）**：$\operatorname{HV}$ 的数值强烈依赖于参考点 $\mathbf{r}_{\text{ref}}$ 的选取位置以及各目标分量的量纲/缩放比例；且它本质上是**前沿集合指标**而非单样本通用得分。因此，[ASTRA_ROUND4_SCORING_AND_VALIDATION.md](external-history/astra_audit/ASTRA_ROUND4_SCORING_AND_VALIDATION.md#L83) 明确裁定：$\operatorname{HV}$ **绝不能作为默认单候选得分**；仅当在**单一固定契约**下声明了多目标优化时，才可用契约硬上限盒（如 `(MassCap, disp_allow, sigma_allow_p99)`）作为事前注册的固定 $\mathbf{r}_{\text{ref}}$ 并按无量纲范围归一化为相对超体积 $\operatorname{HV}(S, \mathbf{r}_{\text{ref}})/\operatorname{HV}_{\text{box}}$，仅作该契约下的集合前沿单调参考（单目标减重若存在可追溯认证下界 $m_{\text{LB}} > 0$，则直接报告 $m_{\text{LB}}/m_* \le 1$；注意 OEM 参考设计质量仅作对照，不是理论下界）。
   - **跨系统聚合与联合达标概率**：当比较不同模型或不同系统（$A$ vs $B$），且两者严格通过率 $P(F=1)$ 不同时，**严禁仅按“可行样本条件均值 / 条件 HV”排榜**——否则某系统跑 10 次失败 9 次、仅靠 1 次侥幸极轻量化幸存样本就会击败稳定 10/10 通过但略重的系统！科学做法是在事前声明的工程目标阈值向量 $\mathbf{t}$ 下报告**联合达标概率（Joint Attainment Probability）**：
     $$P\big(F=1,\; \mathbf{f}(x) \le \mathbf{t}\big)$$
     （例如在 `T4` 上报告 $P(F=1,\; m_* \le t)$），并与严格通过率 `pass@1`、条件可行样本量及可行前沿并列披露。

---

## 模块三：Round 4 遗留 0–100 拍脑袋加权分塌缩根因与 V5 开放流形架构启示

### 3.1 Round 4 实盘 37 局二值塌缩现象与精确数学根因

在 Round 4 先导导出（37 个独立 episode，seed 0，9/16 题，含 14 局 `B31` 谱系）中，现行打分体系交出了一份极端失真的分布（[ASTRA_ROUND4_SCORING_AND_VALIDATION.md §1–2](external-history/astra_audit/ASTRA_ROUND4_SCORING_AND_VALIDATION.md#L11-L40)）：
- **实盘分布**：**`24` 局全为 `100.0`，`13` 局全为 `0.0`，中间分（`0 < C < 100`）literally 为 `0` 局**（按题族：`T1` 18/22、`T2` 5/14、`T4` 1/1；按等级：`L1` 7/11、`L2` 7/10、`L3` 5/10、`L4` 5/6；注：主榜外的 Witness #2 在 T4 因通过名义与联合工况但未过 4 项单态活跃度检查，得过 `29.36`，说明并非公式完全不可能吐出中间值，而是在真实模型响应区间内系统性塌缩到了两端）。

回查 [layer5b_judge.py](../cad_harness/layer5b_judge.py#L1599-L1651) 与审计复盘，对适用领域量规的 `ECO` 题目，现行连续分表达式在舍入前可精确化简为（默认权重 `w_s=0.35, w_t=0.25, w_e=0.40`）：
$$C = 100\, I_{\text{cat}}\, \big(0.35\, U_{\text{static}} + 0.25\, U_{\text{topo}} + 0.40\, u\big)\big(0.30 + 0.70\, u\big), \qquad u = \frac{n_{\text{effective pass}}}{n_{\text{expected}}}$$
（当无 `ECO` 变体且含领域插件时，退化为 $0.70\, U_{\text{static}} + 0.30\, U_{\text{topo}}$ 且 `eco_factor = 1.0`；当既含 GT 又含领域插件时，$U_{\text{static}}$ 为 `0.50 * g1_utility + 0.50 * sub_domain_u`。）

该公式在**底部**和**顶部**同时触发了数学塌缩：

1. **底部塌缩（`I_cat` 连乘归零与 `anti_dead_param` 误杀）**：
   - 13 个失败局中，6 局 `SYNTAX_OR_POLICY`、4 局 `EXEC_OR_TOPO` 未进入物理量测即直接归零；
   - 其余 3 局 `ECO_OR_ANTI_CHEAT` 中最典型的是 **Kimi T2-L3**（[ASTRA_ROUND4_SCORING_AND_VALIDATION.md §1–2](external-history/astra_audit/ASTRA_ROUND4_SCORING_AND_VALIDATION.md#L5)）：它生成了可量测的有效实体，但因 `BB1/BB2` 在**名义、`+Z` 与 `-Z` 三个状态**均实测出 `215.34 mm³` 的扳手圆柱干涉，导致名义态与变体均未通过（`nominal_passed=false`、`effective_passed_variants = 0/2`；注：Astra 审计明确指出，因日志原因条数截断，其余量规是否全部通过须依赖原始评分卡或回放核实，旧简报中“名义通过”的措辞与实盘记录矛盾）。而在 [layer5b_judge.py#L1606](../cad_harness/layer5b_judge.py#L1606) 中：
     ```python
     anti_dead_param_ok = (effective_passed_variants > 0) if expected_total > 0 else True
     ```
     当所有变体因**下游扳手访问失败**而未通过时，即使两个被编辑零件实际都做出了正确的参数响应，`anti_dead_param_ok` 仍强制置 `False`，导致硬化门禁 `I_cat = 0.0`——连乘后把整题直接抹成 `0.0`，与一行接口代码未产出的 `DeepSeek` 完全无法区分！反过来，只要有 1 个状态侥幸通过就能骗过 `anti_dead_param_ok`，即便另一个控制参数完全死参数不响应。

2. **顶部塌缩（多分量阈值饱和、双重计权与无物理汇率）**：
   - 当全部变体过门禁时，$u = 1 \implies (0.30 + 0.70 u) = 1.0$；
   - 各子效用函数普遍存在**平台饱和**：`g1_utility` 中的 `u_cd`、`u_p95`、`u_area` 采用 $\exp(-\max(0,\, \text{val}/\text{lim} - 1))$（[layer5b_judge.py#L1119-L1121](../cad_harness/layer5b_judge.py#L1119-L1121)），只要不超阈值一律饱和为 `1.0`；`g2_utility` 过门禁即 `1.0`；`mp_utility` 过门禁即 `1.0`；`s4_fea_plugin.py` 中的 `u_stress`、`u_disp` 在低于许用上限时同样饱和为 `1.0`（仅 `u_mass` / `u_compact` 在超出 `mass_ref_kg` / `ref_volume_mm3` 时衰减，而 Round 4 通过的 24 局全部触达饱和平台，集体并列 `100.0`）。
   - 更本质的缺陷在于：**`u` 在公式中出现了两次**（内层 `0.40 u` + 外层乘子 `0.30 + 0.70 u`），且 `(0.35, 0.25, 0.40)` 权重之间**没有任何物理汇率**（例如多少毫米的几何偏差等价于多少比例的共享边或多少个 ECO 变体），无法经受跨题型与跨家族的工程审视。

---

### 3.2 对 V5 三层开放流形 Judge 架构的直接设计约束

综合模块一的 A 类失效铁证、模块二的 B 类理论框架与模块三的 Round 4 塌缩教训，**V5 三层开放流形 Judge** 必须刚性贯彻以下 5 条架构约束：

1. **废除加权 0–100 标量总分，确立字典序可行优先为主榜终点（Lexicographic Feasibility-First）**：
   - 主榜唯一头号指标锁定为冻结义务清单 $K_i$ 上的严格工程通过率 **`strict_pass`（$F_i \in \{0, 1\}$，`pass@1`）**；永久退役任何拍脑袋百分比加权 0–100 连续分。
2. **Layer 1（离散交付、拓扑与反作弊硬门禁 + `UNGRADABLE` 隔离）**：
   - 严格区分交付/语法/策略拦截、几何有效性与单连通性（如 `C3D10` 全单元连通、禁止零面积单点加载）、离散反作弊门禁（防坐标表走私、抗全局仿射 ICP、防 `abs(delta)` 伪响应、Go/No-Go 孔与领口壁厚、禁止空变体静默通过）；
   - 将局部 `ECO` 位移响应与下游扳手/夹具访问解耦记录，修复 `anti_dead_param` 连坐误杀；并将缺失资产/网格器/求解器基础设施故障严格隔离为 `JUDGE_UNGRADABLE`（零混入、零默许 `1.0`）。
3. **Layer 2（不可行域的表示不变缺陷度量与漏斗深度）**：
   - 按 `(port, state)` 粒度落盘 `pass / fail / not_applicable / unreached / ungradable`、原始工程测量值及不确定度；
   - 报告最深已达成适用里程碑前缀 $S_{\text{stage}} \in \{0..5\}$（交付 → 有效几何 → 名义装配 → 名义功能 → 全部单变量 → 联合工况）与端口组完成覆盖率 $c_{\text{cov}}$；
   - 采用事前冻结、同量纲工程尺度 $s_k$（如扳手扫掠体积 $\pi R^2 L$，绝不用内核 $\varepsilon$）计算无量纲违约度 $v_{ks} = e_{ks}/s_k$ 与 $V_\infty$（标注 $c_{\text{cov}}<1$ 时的下界语义），并保证并集干涉体积 $|X \cap \bigcup_j O_j|$、去重别名与 B-Rep 分面无关接触面积的不变性。
4. **Layer 3（可行流形内的多解包容与目标分化）**：
   - **完全替代唯一外形 GT**：禁止用参考件表面 $\text{CD}/\text{IoU}$ 判决自由外形或异构拓扑题（T2/T4/非唯一 ECO），通过**双向可追溯矩阵 + 双可执行正控（含 Witness #2 异构合法解）+ 专一性单缺陷反例**验证裁判只守物理与接口约束、不误杀合法创新解；
   - **按是否声明优化目标分轨处理**：对 `T1`/`T3` 等无优化目标的达标任务，所有可行解在工程分上诚实平局（`F=1`，附工程安全余量物理读数）；对 `T4` 及未来轻量化 `T2` 等显式声明减重/多目标任务，在可行流形上依据**最劣工况物理向量 $\mathbf{f}(x)$** 引入 $\varepsilon$-支配（考虑 FEA 网格不确定度）、认证下界比 $m_{\text{LB}}/m_*$ 或固定契约有界相对超体积作前沿参考，并以**联合达标概率 $P(F=1,\ \mathbf{f}(x) \le \mathbf{t})$** 消除跨系统不同通过率下的幸存者偏差。
5. **全量回放与独立控制集准入闸门**：
   - 保留原始 STEP 与状态清单哈希实现零不可信代码回放；每族上线前须通过独立双人盲建/盲评、异构正控放行验证与单缺陷突变反例回归测试，确保“零工程废品漏放”与“零合法异构解误杀”同时成立。
