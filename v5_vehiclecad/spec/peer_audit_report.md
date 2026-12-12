# `[Spec·PeerAudit]` V5 题型规格与契约产物独立审计报告（Round 2 复审终裁版）

- **审计员身份**：`[Spec·PeerAudit]`（同级独立盲审员，逐行核读并程序化验证）
- **被审对象（`v5_vehiclecad/spec/`）**：
  - [V5_TASK_SPEC_RULEBOOK.md](V5_TASK_SPEC_RULEBOOK.md)（V5.1 复审修订版）
  - [task_spec_contract.schema.json](task_spec_contract.schema.json)（纯 Draft 2020-12 JSON Schema）
  - [task_spec_contract.json](task_spec_contract.json)（纯实例数据，`spec_version: 5.1.0`）
  - [l3_xiaoluo_audit.md](l3_xiaoluo_audit.md)
  - [l3_threshold_audit.md](l3_threshold_audit.md)
- **复审日期**：2026-12-10

---

## 一、Round 2 复审总裁决：**`PASS`（0 P0 / 0 P1 / 2 非阻断 P2，准予放行下游只读对接）**

### 复审核心结论
- Round 1 检出的 **全部 6 项 P0 阻断项、3 项 P1 高优项及 3 项 P2 优化项均已 100% 实质性闭环**，经独立 Python 脚本（`jsonschema 4.25.1` Draft 2020-12 正反测试 + `manifest_24_registry.json` 逐字段比对 + 3D 包围盒空间相交核验 + T4 非共线载荷向量夹角计算 + 目录洁净度扫描）全部复现通过。
- 仅留 **2 项非阻断 P2 建议**（L3 历史底稿中段表格 2 处旧措辞残留、JSON Schema 跨字段防御规则可进一步收紧），不影响 `JudgeMentor` 与 `DifficultyMentor` 只读消费契约。

---

## 二、Round 1 缺陷项逐条复核闭环表（12/12 全部 CLOSED）

| 原编号 | 级别 | 复核结论 | 独立实证证据（文件 + 行号 + 程序实测） |
|---|---|---|---|
| **`P0-1`** | P0 | **CLOSED** | [task_spec_contract.schema.json](task_spec_contract.schema.json#L1-L59) 已拆离为纯 Draft 2020-12 Schema 且根级锁定 `"additionalProperties": false`（L7）；[task_spec_contract.json](task_spec_contract.json#L1-L15) 为纯实例数据。`Draft202012Validator.check_schema` **PASS**，正向校验 **0 报错**，根级拼错键（`sample_spec`）与注入 `$defs` 均被**精准拦截**。 |
| **`P0-2`** | P0 | **CLOSED** | T4 已拆为两条独立 `SampleSpec`：[task_spec_contract.json](task_spec_contract.json#L584-L643)（`V5_EXEMPLAR_T4_MAIN_B31_RAIL_MOUNT`, `track: "main"`）与 [L645-L697](task_spec_contract.json#L645-L697)（`V5_EXEMPLAR_T4_HPDC_C71KB_G87_TOWER`, `track: "advanced_hpdc"`），全部 5 条样例均无轨道混装。 |
| **`P0-3`** | P0 | **CLOSED** | T4-Main 明确 `Part_118` / `Part_004` 仅作只读包装环境壳，候选人创成水密实体（`Al-6061-T6`, `MassCap=0.62 kg`, `LC1=[700,0,-2200]N` vs `LC2=[0,1400,-700]N`，实测夹角 **`64.8°`** 非共线，去除了走线提示）；T4-HPDC 强制压铸实体化（`min_wall >= 3.0 mm`、禁交 9 开放壳/295 自由边与硬编码台阶表，`AlSi10Mg-HPDC`, `MassCap=3.20 kg`, `LC1=[0,0,8500]N` vs `LC2=[-2400,4200,3000]N`，实测夹角 **`58.2°`** 非共线），力学参数与 ROI 面积全部完备。 |
| **`P0-4`** | P0 | **CLOSED** | 旧 T1 铰链与易过开放圆弧梁 `G_5` 均已退场（[L98](task_spec_contract.json#L98)）。新样板 `V5_EXEMPLAR_T1_B31_OBLIQUE_BRACKET`（[L399-L444](task_spec_contract.json#L399-L444)）基于 `VCB_B31__Part_047` 接口派生为 100% 2D 可标注水密实体，含 `22.5°` 辅助斜基准与双同轴斜孔、剖面避让腔、0 自由 Bezier 样条，且如实标注 `asset_readiness: "needs_2d_drawing_and_solid_authoring"`。 |
| **`P0-5`** | P0 | **CLOSED** | 旧正交泄方程 `V4_T2_L4_B31_9OF10_NODE` 已列入 `retired_families`（[L26-L32](task_spec_contract.json#L26-L32)）。新样板 `V5_EXEMPLAR_T2_B31_BPILLAR_ROOF_NODE`（[L446-L510](task_spec_contract.json#L446-L510)）锚定 `Part_049 + Part_067 + Part_069`，经 3D AABB 核验三件两两**真实相交（`AABB_dist = 0.0 mm`）**，无坐标公式泄露，纠偏了原 85 mm 外 `Part_135` 错锚。 |
| **`P0-6`** | P0 | **CLOSED** | T3 `V5_EXEMPLAR_T3_B31_ROOF_COUPLED`（[L512-L582](task_spec_contract.json#L512-L582)）明确双父件实体化料厚（`Part_147: 0.7 mm`, `Part_045: 1.0 mm`），使 `<= 0.5 mm³` 实体穿模量规物理生效（并在 Schema [L371](task_spec_contract.schema.json#L371) 保留薄壳分支替代模式）；新增 3 处锁定互换基准（含 2 处非共享专属基准）与开放壳邻件 `Part_067`（AABB 实测与双父件均为 `0.0 mm` 相交）最小距离量规；如实标 `needs_blind_parent_py_authoring`。 |
| **`P1-1`** | P1 | **CLOSED** | [l3_xiaoluo_audit.md](l3_xiaoluo_audit.md#L22) 已移除退役连续分背书，[L25-L34](l3_xiaoluo_audit.md#L25-L34) 已同步 V5 硬核 L1 起步门槛与 `>= 6` 反例标准。 |
| **`P1-2`** | P1 | **CLOSED** | `defect_specific_negatives` 恢复 `minimum: 6`（Schema [L272](task_spec_contract.schema.json#L272) 及 4 族全为 `6`）；`eco_parameters` 全面结构化为 `EcoParameterSpec`；`gauge_and_load_requirements` 通过 `allOf + if/then` 强绑定 4 套分族严格子 Schema（实测缺字段/越下限全部拒绝）。 |
| **`P1-3`** | P1 | **CLOSED** | 全族新增 `geometry_representation` 与 `open_shell_neighbor_metrology`，T1/T2/T3/T4 交付形态明确锁定 `watertight_solid`，开放壳邻件强制启用 B-Rep 表面最小距离。 |
| **`P2-1`** | P2 | **CLOSED** | [V5_TASK_SPEC_RULEBOOK.md](V5_TASK_SPEC_RULEBOOK.md#L19-L22) 增补 3 行《关键术语速查》并清理主表内部架构代号。 |
| **`P2-2`** | P2 | **CLOSED** | 契约与规则书已剥离 `Gmsh/CalculiX`、`C3D10/CPS6`、墙钟超时与异常桶细节，在 `boundary.non_intrusion_zones`（[L11](task_spec_contract.json#L11)）与总表 [L51](V5_TASK_SPEC_RULEBOOK.md#L51) 明确交还 `JudgeMentor`。 |
| **`P2-3`** | P2 | **CLOSED** | [l3_threshold_audit.md](l3_threshold_audit.md#L35) 已精确分列 Stage 5B 6 处漏洞（含缺标称孔静默跳过圆度检查）+ Runner 空变体字典漏洞。 |

---

## 三、Round 2 独立程序化验证实录

### 3.1 JSON Schema 正反测试结果（`jsonschema 4.25.1`, `Draft202012Validator`）
- **Meta-Schema 合法性**：`Draft202012Validator.check_schema(schema)` → **`PASS`**
- **正向校验**：`task_spec_contract.json` 对 `task_spec_contract.schema.json` → **`0 errors`（PASS）**
- **负向测试（核心 8/8 精准拒绝）**：
  1. 根级拼写错误多余键（`sample_spec`）→ **REJECTED**（`Additional properties are not allowed`）
  2. 根级混入 Meta-Schema 键（`$defs`）→ **REJECTED**（`Additional properties are not allowed`）
  3. `defect_specific_negatives = 5`（`< 6`）→ **REJECTED**（`5 is less than the minimum of 6`）
  4. T4 缺失 `mass_cap_kg` → **REJECTED**（`'mass_cap_kg' is a required property`）
  5. T4 `load_cases` 少于 2 组 → **REJECTED**（`minItems: 2`）
  6. `eco_parameters` 退化为字符串 → **REJECTED**（`not of type 'object'`）
  7. T2 缺失 `neighbor_clearance_mode` → **REJECTED**（`required property`）
  8. T3 `locked_datums` 少于 2 处 → **REJECTED**（`is too short`）

### 3.2 注册表事实、3D 空间相交与非共线载荷核验
- **`manifest_24_registry.json` 逐件比对**：5 条样例共引用 10 次北汽零件（`Part_047, Part_049, Part_067, Part_069, Part_147, Part_045, Part_118, Part_004, G_87`），`track / layer_tier / gt_faces / gt_bounds_mm` **10/10 完全一致（0 偏差）**。
- **3D 包围盒空间相交核验**：
  - T2 `Part_049 ↔ Part_067`：`AABB_dist = 0.0 mm`（相交区 `X[1346.93, 1873.77], Y[-693.16, -668.01], Z[1273.45, 1303.90]`）；与 `Part_069` 两两 `AABB_dist = 0.0 mm`；
  - T3 `Part_147 ↔ Part_045 ↔ Part_067`：两两 `AABB_dist = 0.0 mm`；
  - T4-Main `Part_118 ↔ Part_004`：`AABB_dist = 0.0 mm`（相交区 `X[2156.48, 3104.72], Y[-728.95, -468.20], Z[126.62, 230.81]`）。
- **T4 非共线载荷向量核验**：
  - `T4-Main`：`LC1 (2308.7 N)` 与 `LC2 (1565.2 N)` 夹角 **`64.8°`**；
  - `T4-HPDC`：`LC1 (8500.0 N)` 与 `LC2 (5692.1 N)` 夹角 **`58.2°`**。

### 3.3 文件洁净度核查（Round 2）
- `v5_vehiclecad/spec/` 仅含 6 个正式文件（总表、Schema、契约实例、2 份 L3 审计、本报告），无临时垃圾文件；
- `v5_spec/` 外在 `19:44` 后变动仅涉及平行 `v5_judge/` 与飞书后台心跳状态文件，`cad_harness/` 零侵入。

---

## 四、Round 2 遗留非阻断建议（P2，共 2 条，不阻断放行）

1. **`[P2-R2-1]` [l3_threshold_audit.md](l3_threshold_audit.md#L23-L25) 第二节表格有 2 处历史底稿旧措辞残留**：
   - L23（T1 L1）仍留有 `双曲扫掠截面`（旧 `G_5` 口径），L25（T3 L1/L4）仍留有 `1 处锁区互换` 与 `carrier+cover`；虽然同文件 L43 已注明最终以 `V5_TASK_SPEC_RULEBOOK.md` 与 `task_spec_contract.json` 为准，建议顺手将 L23/L25 与总表完全同步，消除文档内微小漂移。
2. **`[P2-R2-2]` [task_spec_contract.schema.json](task_spec_contract.schema.json#L44-L51) 与 [L519-L536](task_spec_contract.schema.json#L519-L536) 可选 Schema 跨字段防御增强**：
   - 当前实例 100% 合规，但在负控注入测试中发现纯 Schema 尚未拦截两类极端误编：① `SampleSpec` 中 `track="main"` 但 `baic_parts` 内 `role="target_part"` 标为 `advanced_hpdc`（可在 `SampleSpec.allOf` 增加按 `track` 的 `if/then` 约束）；② `task_families` 重复 `family_id`（可加 4 条 `contains` 确保 4 大题族各出现一次）；③ `EcoParameterSpec` 的 `min_delta <= max_delta`（由消费端加载断言检查即可）。

---

## 五、历史归档：Round 1 初审记录（`BLOCK`，全部 P0/P1/P2 均已于 Round 2 闭环）
- Round 1（2026-12-10 19:44）初审裁决为 **`BLOCK`**，查出 6 项 P0（`P0-1` Schema/实例混装、`P0-2` T4 双轨混装、`P0-3` T4 开放壳塞入实体 FEA 且缺力学参数、`P0-4` T1 误选易过开放圆弧梁 `G_5`、`P0-5` T2 复用正交泄方程旧题并错锚 85 mm 外 `Part_135`、`P0-6` T3 零厚度壳体积穿模失效）、3 项 P1（`l3_xiaoluo_audit.md` 旧门槛/旧计分冲突、契约字段宽松与反例降标、开放壳与 T1 交付形态口径缺口）及 3 项 P2（术语注脚、求解器解耦、`l3_threshold_audit.md` 6+1 漏洞归因精度）。上述全部 12 项已在 V5.1 修订版中核验闭合。
