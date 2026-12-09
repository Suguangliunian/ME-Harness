# ME-Harness 双沙盒隔离运行层（`dual_sandbox/`）

本目录在 **完全不改动上游 `ME-Harness`（`无沙盒版@2c33c2a`）任何一行代码** 的前提下，为 FunCAD-Harness + `funcad_scoring` + `trial_difficulty` 提供严格的**生成 / 评测双沙盒物理隔离控制面**，且整个控制面 **零第三方 Python 依赖**（纯 Python 3.11+ 标准库）。

## 1. 架构与物理拓扑

支持两种部署模式（通过 `runtime.gen_backend` 切换）：

1. **跨机生产模式（`gen_backend = "remote-ssh-bwrap"`，推荐：Pro6000 生成 + A100 评测）**：
   - **Host Trusted Control Plane（A100 宿主机）**：运行 Intake Gatekeeper、Handoff Gatekeeper、Feedback Sanitizer、IPC Watcher 与发布完整性校验（`verify-release`）。
   - **Generation Sandbox（Pro6000，`uid 20001`，`bwrap + jail.py`）**：
     - 由 A100 通过**单向 SSH** 派发（Pro6000 上无回连 A100 的私钥，且永远不存放 `funcad_scoring/`、`eval_vault/`、`reports/`、`binding.py` 或 Eval 凭证）。
     - `bwrap` 隔离 `net / pid / ipc / uts / mount` 命名空间，使用空 `--tmpfs /personal_fast_storage` 遮蔽宿主机无关目录，仅只读挂载 `funcad-cad` /（可选）`funcad-chrono` / 剔除评分与测试代码后的 `gen_sdk`。
     - `jail.py` 降权至 `uid 20001`（`CapEff=0`、`NoNewPrivs=1`、`setrlimit`），所有外网出口必须经由容器内 `127.0.0.1:3128 -> /run/egress.sock` 转发至 Pro6000 宿主机 `AllowlistEgressProxy`（仅允许白名单 LLM API 域名 + 443 端口，拒绝直连/IP/私网/metadata，全程记录 `egress.jsonl`）。
   - **Evaluation Sandbox（A100 原生 Docker Engine，`overlay2` + `userns-remap` 自动适配）**：
     - **`eval_compute`（`uid 20002`，`--network=none`）**：只读挂载完整 `/opt/funcad-release` 与已验签的不可变 `handoff/rXX`，零 API 凭证，通过内存级 `sandbox_binding.bind_worker` 工厂拦截禁止 Author、将 Reviewer 请求经 `/eval_ipc` 路由给宿主机；在完全断网环境下执行 `build123d` + `PyChrono 10.0.0` + 10Hz STEP B-Rep 运动审计 + `publication_valid()` + `funcad_scoring.reporting.generate()`。
     - **`eval_reviewer`（`uid 20003`，临时容器）**：整个项目目录只读挂载，**仅 `reviewer_binding/` 可写**；`/opt/funcad-release/funcad_scoring` 被空只读目录遮蔽；仅注入 `config/credentials/eval/` 凭证并走 `--internal` 网桥上的白名单代理；宿主机在 Reviewer 执行前后对 `design/` 与 `prepared.json` 做全量 SHA-256 防篡改校验。

2. **单机 Docker 复现模式（`gen_backend = "docker"`）**：
   - 在任意带 Docker Engine 的机器（如单台 A100）上，使用 `funcad-gen:v1`（`uid 20001`）与 `funcad-eval:v1`（`uid 20002/20003`）完成全部双沙盒隔离与离线评分。

## 2. 四道安全闸门与 `trial_difficulty` 一致性

| 闸门模块 | 职责 |
|---|---|
| `funcad_sandbox/intake.py` | 清除任务描述中的 URL / 宿主机路径 / 数据集来源头；复制安全附件（拒绝符号链接）；调用上游 `resolve_trial_policy()` 统一判定 `simple (1)` / `medium (2-3)` / `hard (3-5)` 并生成单源 `policy.json` |
| `funcad_sandbox/handoff.py` | 递归扫描 Gen 产出（禁止符号链接、`..`、隐藏目录、ELF 二进制、`.git`/`reviewer_binding` 及 19 个评测/评分禁止文件）；严格 JSON（禁 `NaN`/`Infinity`）与 STEP `ISO-10303-21;` 头校验；先原子 `rename` 再 `chmod 0444/0555` + SHA-256 `manifest.json` 封存 |
| `funcad_sandbox/sanitizer.py` | 闭环迭代回传前仅提取工程缺陷（失败检查、几何碰撞、工况数约束），清洗所有评测/宿主机路径，并通过 `assert_feedback_clean()` 双重断言零泄露 `score`/`stage_points`/`publication_valid`/`binding.py`/`funcad_scoring` |
| `funcad_sandbox/egress_proxy.py` | 纯标准库多线程 HTTP/HTTPS `CONNECT` 白名单代理（同时支持 Docker `--internal` TCP 与 `bwrap` Unix Socket），阻止 IP 字面量、私网/回环/169.254 DNS 解析，并落盘 `vaults/audit/egress.jsonl` |

## 3. 快速上手

### 3.1 构建镜像与初始化

```bash
cd dual_sandbox
bash docker/build_images.sh ..
./bin/funcad-sandbox init
```

> 控制面会自动通过 `docker info --format '{{.DockerRootDir}}'` 检测宿主机是否开启了 `userns-remap`（例如 A100 上偏移为 `165536`，标准 Docker 为 `0`），并自动换算可写挂载目录的宿主机 UID/GID。

### 3.2 跨机配置（Pro6000 Gen + A100 Eval）

在仓库外创建运行时配置（切勿将私钥路径或凭证提交到 Git）：

```toml
[runtime]
eval_backend = "docker"
gen_backend = "remote-ssh-bwrap"

[remote_gen]
enabled = true
host = "<PRO6000_HOST>"
port = 22  # 替换为实际 SSH 映射端口
user = "root"
ssh_key = "/path/to/id_ed25519_pro6000"
known_hosts = "/path/to/known_hosts_pro6000"
remote_work_root = "/personal_fast_storage/funcad-gen-worker"
```

### 3.3 常用命令

```bash
# 1. 红队防泄露审计（Docker 三角色 + 可选 Pro6000 bwrap）
./bin/funcad-sandbox audit-leakage --config /path/to/sandbox.toml

# 2. 单轮评测（oneshot，关闭草图仿真，指定难度）
./bin/funcad-sandbox run \
  --run-id demo_oneshot \
  --task "Drop a 10 mm block under gravity across two trials." \
  --difficulty medium \
  --oneshot \
  --no-draft-sim \
  --deterministic-fixture oneshot_pass_block

# 3. 闭环迭代（r01 72.5 -> 脱敏工程反馈 -> r02 100.0）
./bin/funcad-sandbox run \
  --run-id demo_closedloop \
  --task "Drop a 10 mm block under gravity across first and second trials." \
  --difficulty medium \
  --closed-loop --max-revisions 2 \
  --no-draft-sim \
  --deterministic-fixture closedloop_repair_block

# 4. 离线批量评分（--network=none Docker，支持 --verifier-checkout 重评历史归档）
./bin/funcad-sandbox score /path/to/projects -o /path/to/reports

# 5. 上游 ME-Harness 零改动完整性校验
./bin/funcad-sandbox verify-release
```

## 4. 运行测试

```bash
cd dual_sandbox
python3 -m unittest discover -s tests -p "test_*.py" -v
```
