# 质检数据契约

| 对象 | 字段 | 约束 |
| --- | --- | --- |
| `Conversation` | `conversation_id`、`turns` | `turns` 按对话顺序存储。会话内重复的 `turn_id` 会被 Schema 拒绝。 |
| `Turn` | `turn_id`、`speaker`、`timestamp`、`text`、`source_turn_ids` | 数据导入时为每个会话分配全局唯一的 `conversation_id`，再生成 `conversation_id:消息序号` 形式的 `turn_id`。`timestamp` 使用带时区的 ISO 8601 时间，缺失时填 `null`。 |
| `SemanticAssessment` | `confidence`、`findings` | 一个语义任务返回一次判定。`confidence` 是该任务自报的判定置信度，`findings: []` 表示任务完成且未报告违规。 |
| `SemanticFinding` | `rule_id`、`severity`、`confidence`、`evidence_turn_id`、`evidence_quote` | 置信度范围为 0 到 1，级别为 P0/P1/P2。`evidence_turn_id` 指向本次送检的轮次，`evidence_quote` 保留模型返回的逐字引文。 |

清洗阶段需保留原始轮次。合并客服碎消息时，给合并轮次分配新 ID，按原顺序用换行拼接原文，并通过 `source_turn_ids` 记录组成轮次。原文溯源层将针对送检轮次的 `text` 做逐字比对，并在可信的去标点匹配后回映到原文位置。

可由 `SemanticAssessment.model_json_schema()` 导出语义任务的 JSON Schema。程序化溯源将独立检查证据归属和原文位置。缺少话术与回复超时等代码规则以轮次和事件事实作为依据。接口调用失败或返回格式异常由运行日志单独记录。
