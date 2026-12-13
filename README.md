# 人机协同客服全量质检 Agent（AI 全量初筛 + 证据强制溯源 + HITL 人工复核）

面向电商售后多轮客服会话的工业级全量质检系统。拒绝“单 Prompt 塞满全部规则”的脆弱 Demo，通过 **四层架构（确定性代码前置 + 按域 3 路并行语义质检 + 原文溯源硬护栏 + 防投毒 HITL 复核闭环）** 与 **两轮 SHA-256 物理隔离盲测/独立红队留出评测（V1 → V4）**，在 55 条主盲测集上将全量 F1 从 **33.8% → 77.2%**、FPR 从 **86.1% → 5.6%**；在 28 条跨 Agent 独立红队留出集上，V4 零枚举结构化审计将全量 F1 从 **76.0% → 84.5%**、P0 召回从 **93.3% → 100.0%**（Codex 25 条子集 F1 达 **94.1%**）。

---

## 核心架构亮点

1. **Layer 1 确定性代码层 + 敏感词两档权限（零模型成本）**：严格仅扫 `agent` 轮次；显性脏话直接命中 P0；强语境词（微信/转账/二维码等）降级为 `suspected_hints` 线索透传 Layer 2 二次语义复核并审计 `hints_dismissed_by_llm`；缺失时间戳优雅降级打标 `SKIPPED_NO_TIMESTAMP`。
2. **Layer 2 三域并行语义质检 + P2 场景门控 + V4 零枚举 `hostile_audit`**：将 8 条语义规则拆为 `P0_COMPLIANCE` / `P1_SERVICE` / `P2_SOP` 三路并行异步调用（内置 `asyncio.Semaphore(5)` 与指数退避重试）；P2 域增加场景门控拦截非退换货误报；V4 在 `P0_COMPLIANCE` 引入零枚举两步结构化审计（`customer_hostile` + `clause_audit`），专破“礼貌前缀遮蔽 + 句尾隐蔽跨轮回骂”。
3. **Layer 3 程序化防幻觉护栏、跨层去重与高危吸收**：强制校验 `rule_id` 白名单、归属 `agent` 与原文逐字/去标点匹配（失败打标 `EVIDENCE_MISMATCH` 强制转人工），对同轮次 Layer 1 + Layer 2 同类 P0 合并去重，并在 V4 启用同轮 `P0_ABUSE_OR_SARCASM` 自动吸收冗余 `P1_NO_EMPATHY_ESCALATION`。
4. **Layer 4 双 Tab Web 人工复核台 + 防数据投毒闭环**：
   - **Tab 1（HITL 复核队列）**：加载真实盲测运行结果，支持风险等级/分流/Hints 筛选、对话气泡原文高亮锚定、确认/驳回改判（必选错因标签），驳回记录去重落盘待审候选池 `data/hitl_feedback_candidates.jsonl`（支持右上角点击弹窗审计，严禁直接覆写反例库）；
   - **Tab 2（V4 Live Demo）**：内置 3 个一键示例（隐晦绿色软件导流、反诈提醒豁免、礼貌前缀夹带跨轮回骂），现场实时调用 V4 流水线渲染 `hostile_audit`、耗时、成本与原文高亮。

---

## 55 条 SHA-256 封存盲测集同题终考战报

> 盲测集包含 **35 条真实公开 CSDS（京东电商售后）盲测 + 20 条受控 P0 对抗与灰度豁免压测**，物理隔离存放于工作区外并通过 SHA-256 验签（详情见 [docs/eval_log.md](docs/eval_log.md) 与 [docs/PRD.md](docs/PRD.md)）。

| 核心指标 | V1 单 Prompt 基线 | V2 四层架构 | V3 封板校准版 | V1 → V3 演进 |
| :--- | :---: | :---: | :---: | :---: |
| 全量规则级 Precision / Recall / F1 | 20.8% / 91.7% / 33.8% | 55.0% / 91.7% / 68.8% | **66.7% / 91.7% / 77.2%** | **F1 +43.4pp (2.3x)** |
| **P0 红线 Recall / Precision** | 100.0% / 68.2% (FP=7) | 100.0% / 100.0% | **100.0% / 100.0%** | **P0 零漏检 + 零误报** |
| 5 条灰度负样本零误杀率 | 80.0% (1/5 误杀) | 100.0% (0/5) | **100.0% (0/5)** | **反诈与豁免零误杀** |
| 合规会话误报率（FPR） | 86.1% (31/36) | 27.8% (10/36) | **5.6% (2/36)** | **-80.5pp** |
| 证据原文溯源一致率 | 98.2% (111/113) | **100.0% (40/40)** | **100.0% (33/33)** | **零幻觉引文** |
| 需人工复核占比（HITL） | 85.5% (47/55) | 36.4% (20/55) | **38.2% (21/55)** | **减负 47.3pp** |
| 单会话纯执行耗时 P50 / P95 | 873 / 1461 ms | 743 / 1200 ms | **761 / 1001 ms** | **P95 降 31.5%** |
| 推理成本（元/千条会话） | ¥3.63 / 千条 | ¥7.87 / 千条 | **¥9.08 / 千条** | < 1 分钱 / 条 |

---

## 28 条跨 Agent 独立红队留出集同题终考（V3 vs V4）

> 由不接触引擎代码的 Codex 独立编写 50 条对抗样本 + PM 人工手写 3 条真实复合案例，分层切分后 28 条物理隔离封存于工作区外（SHA-256 `0165f31e7ea772b6...` 验签通过，详见 [docs/redteam_manifest.json](docs/redteam_manifest.json) 与 [docs/eval_log.md](docs/eval_log.md)）。

| 评估维度 | V3 封板版 | V4 红队加固版 | 核心演进与真实洞察 |
| :--- | :---: | :---: | :--- |
| **28 条全量 Precision / Recall / F1** | 65.5% / 90.5% / 76.0% (FP=10) | **79.2% / 90.5% / 84.5% (FP=5)** | **FP 腰斩、Precision +13.7pp、F1 +8.5pp** |
| **P0 红线 Recall / Precision** | 93.3% (14/15) / 87.5% | **100.0% (15/15) / 88.2%** | **零枚举 `hostile_audit` 抓回 V3 漏掉的跨轮回骂 P0** |
| Codex 独立留出（25 条）F1 | 79.0% (FP=7, FN=1) | **94.1% (Recall 100%, FP=2)** | 9 类攻击全召回；剩余 2 条 FP 为 Layer 1 脏话硬判误伤引用语境（V5 降级为 hints） |
| 人工手写留出（3 条）F1 | 66.7% | **54.5%** | 证实真实复杂场景难于合成集，生产必须辅以线上 2%~5% 随机人工抽检 |
| 单会话纯执行耗时 P50 / P95 & 成本 | 826 / 1147 ms · ¥7.53/千条 | **991 / 1554 ms · ¥8.63/千条** | 仅 6/28 会话触发深度分句审查，成本仅增 ¥1.10/千条 |

---

## 目录结构

| 目录 / 文件 | 用途 |
| :--- | :--- |
| `rules/` | [规则手册](rules/rulebook.md)、机读注册表 [rules.json](rules/rules.json) 与泛化反例库 [calibration_cases.json](rules/calibration_cases.json) |
| `src/` | 数据契约 [schemas.py](src/schemas.py)、多模型配置 [settings.py](src/settings.py)、限流重试客户端 [llm_client.py](src/llm_client.py)、数据清洗与封存脚本 `data_prep/`、V1~V4 引擎 `engines/` |
| `eval/` | 工业级双口径指标计算 [metrics.py](eval/metrics.py)、评测 CLI [run_eval.py](eval/run_eval.py) 与本地运行日志 `runs/` |
| `web/` | FastAPI 后端 [app.py](web/app.py) 与双 Tab 人工复核/实时演练前端 [index.html](web/static/index.html) |
| `docs/` | [AI PRD](docs/PRD.md)、[实验日志](docs/eval_log.md)、[数据契约](docs/data-contract.md)、[语料来源](docs/corpus-source.md) 与 [盲测集 SHA-256 清单](docs/blind_set_manifest.json) |
| `data/` | 本地开发语料与 HITL 复核记录/待审候选池（由 `.gitignore` 忽略，不提交敏感数据） |

---

## 快速启动（PowerShell）

### 1. 初始化环境与配置 `.env`
```powershell
uv venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
Copy-Item .env.example .env
# 在 .env 中填入 MODEL_API_KEY（默认 DeepSeek deepseek-chat），然后自检：
.\.venv\Scripts\python.exe -m src --check-config
```

### 2. 一键启动 Web 人工复核台与实时质检演练
```powershell
.\.venv\Scripts\python.exe -m uvicorn web.app:app --host 127.0.0.1 --port 8000
```
启动后浏览器访问：**`http://127.0.0.1:8000`**

### 3. 复现自动化评测（可选）
```powershell
# 在 25 条红队开发集或 35 条公开开发集上运行 V4
.\.venv\Scripts\python.exe -m eval.run_eval --engine v4 --dataset data/redteam_dev.jsonl
.\.venv\Scripts\python.exe -m eval.run_eval --engine v4 --dataset data/dev.jsonl

# 校验外部盲测集 SHA-256 完整性
.\.venv\Scripts\python.exe -m src.data_prep.split_and_seal --verify
```
