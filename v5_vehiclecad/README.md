# VehicleCAD-Bench & ME-Harness V5 合拢版

本目录整合考题契约、六层 CAD Harness、开放题型裁判、事前难度标尺与运行系统。代码、冻结文档和聚合验证底账可独立阅读；**不随包分发实车 STEP、私有题库、历史原始成绩、密钥或消融工作区**。

## 一条命令自检 （仅离线、零 API 调用）

```bash
cd v5_vehiclecad
python -m pytest
```

依赖：Python 3.12+、pytest、numpy；完整难度实证复算另需 scipy、scikit-learn、matplotlib。CAD 几何用例需要 build123d + OCP。`pytest.ini` 禁用缓存，且显式收集 `judge/open_judge_proto.py` 中的 18 个数学回归。缺少外部 CAD 数据或可选几何运行时的用例会显示 `SKIPPED`，不是失败；不要伪造这些资产或把跳过项理解成实车复验通过。

## 架构与阅读路线

| 模块 | 入口 | 职责与已验证指标/边界 |
|---|---|---|
| **六层骨架** `cad_harness/` | `layer1_bundle.py` → `layer2_context.py` → `layer3_runner.py` → `layer4_verifier.py` → `layer5a_exporter.py` / `layer5b_judge.py` → `layer6_report.py`；`cli.py`；`s2_assembly_plugin.py`、`s4_fea_plugin.py` | 不可变题包、公开上下文、沙盒执行、脱敏验证、只读 STEP 裁判、分轨报告。Linux 强隔离用 bwrap/Docker；`LocalSubprocessBackend` 只是 `process_only_dev`，不是物理气隙。单测在 `cad_harness/tests/`。 |
| **冻结契约** `spec/` | `V5_TASK_SPEC_RULEBOOK.md`、`task_spec_contract.schema.json`、`task_spec_contract.json` | T1–T4 四族 × L1–L4；真实 3D 起始门槛、ECO 联动、公开/隐藏切分、Main 与 HPDC 分轨。含 Schema、规则和审稿记录。 |
| **开放裁判** `judge/` | `V5_OPEN_JUDGE_MATH_SPEC.md`、`open_judge_proto.py`、`proto_verification.json` | ① 可行性硬门禁；② 有物理尺度的违约度，含欠测下界；③ 精确 Pareto 前缘与归一化 HV。模拟夹具为 `simulation_only`，不是实车模型成绩或真实 FEA 精度证明。 |
| **事前难度标尺** `difficulty/` | `v5_difficulty_scorer.py`、`run_empirical_validation.py`、`V5_DIFFICULTY_METRIC_REPORT.md` | 无量纲 `D_struct + D_tight + D_deriv`，不使用模型通过率拟合总权重。含验证 JSON、四面板图和针对缩放/旋转/契约缺失的回归。历史性能为回顾性先导，V5 新题结论仍以 `simulation_only` 为限。 |
| **运行系统** `harness_sys/` | `compact_inspect_api.py`、`concurrent_runner.py`、`verify_feedback_engine.py`、`run_verify_ablation.py` | 紧凑几何反馈与 Verify 回执统一 **≤1536 UTF-8 bytes**；429/503 退避、原子 JSONL 修复与配置哈希续跑、模型并发限制。`tool_concurrency_bench.json` 和 `ablation_results.json` 是聚合结果，不是新的实车复跑。26 局试点 `claim_ceiling = pilot`，不得升级成总体因果证明。 |

## 什么是冻结边界？

- `spec/` 的公开实例与 Schema 是下游只读输入；规则书保留其审计诚实声明。
- Layer 5B 只读导出的 STEP，不执行候选代码；公开 Verify 不返回私有评分键、门限或裁判合同。
- 题型门槛、主榜/HPDC 分账、合同 SHA-256 绑定、物理尺度归一化和反馈上限不可为追求分数放宽。
- 历史报告里的数值是当时的证据快照；本地合拢后自检结论以当前终端输出为准。

## 留给后续迭代的接口

1. **出题与裁判适配**：按 `spec/` 新写可完整标注的题包，为 `open_judge_proto.py` 接入真实测量与 FEA；先保留独立异构正控及单缺陷反例。
2. **运行时隔离**：在 Linux 认证 bwrap/Docker 的断网和只读挂载，不要把 Windows `process_only_dev` 当物理气隙。通过 `CAD_HARNESS_PYTHON` 指定 CAD 解释器。
3. **难度泛化**：用未见题族重新登记并检验基线、LOSO 与 Bootstrap，不根据通过率回改零拟合总尺。
4. **反馈与调度**：扩展工具时维持 1536B 硬上限、单变量对照、配置哈希与前瞻预算；机网调用需自行提供合规环境变量，仓库不持有凭据。

历史输入接口属于可选后端，本项目并未假定它们天然存在。`V5_EXTERNAL_DATA_DIR` 指向 `_external_data` 同布局的 `work/cad_harness_stage0/`、`work/adjustable_cad_bench_v1/`；也可单独设置 `V5_B31_PUBLIC_DIR` 指向包含 `assets/` 的公开目录。默认 `_external_data` 和 `_ablation_work` 已忽略且不提交，只有经授权的非私有公开材料才可本地接入。旧 V4 数据缺失时，V5 契约评分仍可运行，旧题对照诊断输出为空。

## 复算与证据边界

- `judge/open_judge_proto.py` 和 `difficulty/verification_results.json` 的冻结内容由单测校验。
- `difficulty/run_empirical_validation.py` 可重建上述难度底账，但需要显式接入历史输入；不要在本目录直接重跑覆盖已审验证快照，建议在独立工作目录比对 SHA-256。
- 报告中的外部历史审计链接只作来源标识，未在本包附带；现有同目录文档均已改为相对链接。
