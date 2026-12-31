# 智扫通 · 扫地机器人智能客服

一个基于 Python、LangChain、Chroma 和 Streamlit 的客服原型。用户可以查询产品用法、排查常见故障，或根据本地示例记录生成使用报告。

| 场景 | 处理方式 | 试问 |
| --- | --- | --- |
| 使用与维护 | 检索已有产品文档，将原文片段与来源交给模型生成回答。 | 滤网能直接用水洗吗？ |
| 故障排查 | Agent 调用文档检索工具，按资料给出操作步骤。 | 机器人回不到充电座怎么办？ |
| 使用报告 | 中间件切换提示词，工具按用户和月份读取示例 CSV，模型整理结果。 | 为 demo-001 生成 2025-01 的使用报告。 |

## 本地运行

需要 Python 3.14（本地验证版本为 3.14.6）和可调用 GLM 对话与 Embedding 模型的智谱 API Key。默认模型在 `config/rag.yml` 中配置。API 接入方式参见[智谱开放平台文档](https://docs.bigmodel.cn/cn/guide/start/introduction)。

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 填写 `ZHIPU_API_KEY` 后运行以下命令。构建索引与聊天会调用配置的模型 API。

```bash
python -m rag.vector_store
python -m streamlit run app.py
```

可将自有 TXT 或带有可提取正文的 PDF 放到 `data/`，再运行入库命令。`.local/chroma` 保存索引。更换 Embedding 模型或更新已有文档时，请移走原索引目录后重建。

## 代码结构

- `app.py` 提供聊天界面、会话内的页面记录和异常提示。
- `agent/` 包含 ReAct Agent、工具注册、中间件和报告提示词切换。
- `rag/` 负责文档切块、向量入库、检索与参考资料汇总。
- `model/` 和 `config/` 管理模型接入和项目配置。
- `data/` 提供虚构的设备指南和使用记录。

## 演示范围

报告读取本地样例，适用于流程演示。页面会展示当前会话的历史消息，每个问题独立传给 Agent。本项目整理自个人 LangChain 学习实践，仓库内文档与 CSV 为演示用样例。
