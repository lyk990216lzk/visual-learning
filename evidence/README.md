# evidence 目录证据说明

生成时间：2026-11-30

本目录保存第五章综合实验的过程证据和结果证据，覆盖依赖治理、静态分析、构建测试、文档工程、代码审查以及 AI 辅助记录。本说明用于实验报告填写、提交核查和后续复现。

## 一、文件清单与用途

| 文件 | 证据类型 | 主要内容 | 对应实验内容 |
|---|---|---|---|
| `README.md` | 目录说明文档 | 说明 evidence 目录中每个证据文件的用途、来源和报告对应关系 | 证据目录索引 |
| `deps.txt` | 依赖清单证据 | Python 依赖冻结清单，记录 Django、torch、torchvision、ultralytics 等包及版本 | 任务二：依赖治理 |
| `pip-audit.json` | 依赖漏洞扫描证据 | pip-audit 原始 JSON 结果。当前解析为 47 个依赖、0 个漏洞 | 任务二：依赖安全扫描 |
| `ruff-report.txt` | 静态分析证据 | Ruff 检查结果，共 312 项，其中 226 项可自动修复，主要为风格、未使用导入、类型写法等问题 | 任务二/任务四：静态代码分析 |
| `build.log` | Docker 构建过程证据 | 记录 Docker 构建阶段，包括构建上下文加载、Dockerfile 解析、依赖安装过程 | 任务二：构建过程记录 |
| `frontend-build.log` | 前端构建证据 | 记录 `npm run build` 实测过程，Node v22.22.2、npm 10.9.7，Vite 6.4.3，2262 个模块转换成功，退出码 0 | 任务二：前端构建验证 |
| `test.log` | 后端测试摘要证据 | 简略记录 Django 测试 13 项通过，MySQL 8.0.46 | 任务二：测试证据摘录 |
| `test-report.log` | 后端测试完整证据 | 记录 Django 在 MySQL 8.0.46 环境下运行 13 个测试，耗时 2.704s，结果 OK，退出码 0 | 任务二：后端测试验证 |
| `callgraph.md` | 模块调用图证据 | 整理识别历史、训练任务、模型删除等调用链；记录 AI 解释 4 条中 2 条准确、2 条不准确 | 任务一：AI 辅助代码理解 |
| `review.md` | 代码审查证据 | 对提交 `a460f22` 的审查记录，列出 R1-R5 共 5 条问题；记录重合度为 0% | 任务四：代码审查、重合问题数 |
| `doc-diff.md` | 文档差异证据 | 记录 README 及相关文档相对基线 `a460f22` 的差异，统计 3 files changed，+2963 / -259 | 任务三：文档工程 |
| `ai-conversation.md` | AI 对话过程证据 | 按任务一至任务四整理 8 条 AI 辅助记录，包括提示词、AI 输出、人工修正和采纳情况 | 表4、表5、表6、表7、表14、表16/表17 |
| `dependabot.yml` | Dependabot 配置草案证据 | 记录 pip/npm 每周检查、patch 分组、PR 数量限制、忽略 torch/torchvision 大版本升级等配置 | 任务二：依赖自动更新配置草案 |

## 二、按实验任务对应关系

| 实验任务 | 主要证据文件 |
|---|---|
| 任务一：AI 辅助编程 | `ai-conversation.md`、`callgraph.md`、`ruff-report.txt` |
| 任务二：软件构建与依赖治理 | `deps.txt`、`pip-audit.json`、`ruff-report.txt`、`build.log`、`frontend-build.log`、`test.log`、`test-report.log`、`dependabot.yml` |
| 任务三：软件文档工程 | `ai-conversation.md`、`doc-diff.md` |
| 任务四：代码审查 | `ai-conversation.md`、`callgraph.md`、`review.md`、`ruff-report.txt` |

## 三、提交状态与说明

第22次提交 `7d9902c` 已推送至远程仓库 `origin/main`，新增 4 个过程证据文件：`evidence/ai-conversation.md`、`evidence/doc-diff.md`、`evidence/frontend-build.log`、`evidence/test-report.log`。该提交不改变业务代码和 Dependabot 配置，主要用于完善实验证据链，保证实验过程可追溯、可核查、可复现。

本文件 `evidence/README.md` 是在第22次提交之后补充的证据目录说明文档。当前它属于新增未提交文件，如需纳入 Git 历史，可作为第23次提交提交并推送：

> 第二十三次提交：补充 evidence 目录证据说明文档

推送内容建议写：

> 第23次提交新增 `evidence/README.md`，用于汇总 evidence 目录中各证据文件的类型、用途、对应实验任务和提交状态，便于实验报告填写、提交核查和后续复现。本文件不修改业务代码、Dependabot 配置和已有证据文件，只补充证据目录说明。

## 四、注意事项

1. `evidence/dependabot.yml` 是早期配置草案，文件头仍写有“当前仓库未配置，仅作草案”。最终配置应引用仓库根目录下的 `.github/dependabot.yml`，并提交号 `193a43a` 和 `907b52a` 作为追溯依据。
2. `build.log` 只记录 Docker 构建过程的一部分，未显示完整构建成功。若报告需要证明构建成功，应优先引用 `frontend-build.log`；若描述 Docker 构建，应如实写为“构建过程记录”或“构建尝试记录”。
3. 当前 `pip-audit.json` 的解析结果为 47 个依赖、0 个漏洞。若报告中填写过具体 CVE，应再次核对该结果来源，避免证据与结论不一致。
4. `review.md` 中记录人工审查 5 条问题、Ruff 静态检查 312 项、重合度 0%，可用于填写“重合问题数”和代码审查结论。
