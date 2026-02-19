# RAG 项目 - 基于 FAISS 和 LangGraph 的检索增强生成系统

本项目是一个用于练手的 **RAG（检索增强生成）** 系统，包含三个核心模块：
- **知识库构建**（`Knowledge_FAISS.py`）：从 Pandas DataFrame 加载文档，支持多种分块策略，可生成段落摘要，使用 DashScope 嵌入模型和通义千问 Rerank 模型进行向量化存储与检索。
- **对话代理**（`AugmentedChat.py`）：基于 LangGraph 构建的智能问答代理，集成 `retrieve` 工具，支持常规检索与 HyDE（假设性文档嵌入）模式，利用大语言模型（LLM）生成最终答案。支持多轮对话，会通过sqllite将对话信息存入本地文件中。
- **Gradio 界面**（`gradio_ui.py`）：提供友好的 Web 交互界面，可动态配置模型参数、知识库路径，并实时查看检索过程与结果。

![截图1](./images/hybrid.png)
![截图2](./images/HyDE.png)

本项目数据源自[此处](https://github.com/yanqiangmiffy/Chinese-LangChain)
我自己做的时候，筛选了一些科乐美相关的条目，做了一个小数据集的RAG [筛选后的数据集链接](https://pan.baidu.com/s/1JcJeno0IcPQVuvMkqnHhzw?pwd=g22h) 提取码: g22h

## ✨ 功能特点

- **灵活的文档分块**：支持递归字符分割、按段落分割、整行作为文档三种方式，满足不同文本结构需求。
- **段落摘要生成**：可选为每个段落生成摘要，并作为元数据存储，提升检索语义丰富度。
- **混合检索**：可同时检索原文与摘要，扩大召回范围。
- **重排序（Rerank）**：利用通义千问 rerank 模型对召回结果进行精排，提高准确性。
- **HyDE 检索模式**：将用户问题转换为假设性文档再检索，增强语义匹配。
- **持久化存储**：知识库（FAISS 索引+配置）可保存至本地，支持断点续建。
- **对话记忆**：基于 SQLite 和 LangGraph checkpointer 实现多轮对话状态管理。
- **可视化界面**：Gradio 提供参数配置、对话交互、检索过程展示，便于调试与演示。

## 📦 安装

### 环境要求
- Python 3.10+
- 依赖库见 `requirements.txt`（建议使用虚拟环境）

### 安装步骤
1. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

## 🚀 快速开始

### 1. 构建知识库
知识库构建脚本 `Knowledge_FAISS.py` 支持通过 TOML 配置文件运行。

**准备数据**：将文本数据放入文件（如 `wikibaike_passage_sub.txt`），每行一条记录。

**创建配置文件**（如 `config.toml`）：
```toml
[knowledge_base]
model = "text-embedding-v4"
api_key = "sk-xxxxx"
split_method = "row" # `recursive`, `paragraph`, `row` 3种方式
chunk_size = 500
chunk_overlap = 50
paragraph_separator = "\n"
paragraph_summary = true  #是否使用AI给文档做一个摘要
paragraph_summary_model = "qwen-plus"
paragraph_summary_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
paragraph_summary_api_key = "sk-xxxxx"
paragraph_summary_prompt = ""
rerank_model = "qwen3-rerank"
rerank_api_key = "sk-xxxxx"

[data]
text_column = "raw_text" # 文档在pandas中的列名
metadata_columns = [] # pandas中的，该文档的元数据列（如果有的话）

[output]
folder = "./kb_output"
```

**运行构建**：
```bash
python Knowledge_FAISS.py --config config.toml
```
构建过程中会自动将数据分块、向量化、生成摘要（如果启用），并保存到指定文件夹。

### 2. 启动对话界面
编辑 `gradio_ui.py` 中的默认参数（如 API 密钥、知识库路径），或直接通过界面配置。

运行：
```bash
python gradio_ui.py
```
访问终端输出的本地 URL（通常是 `http://127.0.0.1:7860`）即可打开对话界面。

### 3. 使用示例
在界面左侧配置模型参数和知识库路径，点击“新建对话”初始化代理。然后在输入框提问，系统会自动判断是否需要检索，并返回答案。右侧面板会显示检索使用的查询语句和召回结果。

## ⚙️ 配置说明

### Knowledge_FAISS 参数
| 参数 | 类型 | 说明 |
|------|------|------|
| `model` | str | DashScope 嵌入模型名称，如 `text-embedding-v3` |
| `api_key` | str | DashScope API 密钥 |
| `split_method` | str | 分块策略：`recursive`, `paragraph`, `row` |
| `chunk_size` | int | recursive 模式下的块大小（字符数） |
| `chunk_overlap` | int | recursive 模式下的块重叠大小 |
| `paragraph_separator` | str | 段落分隔符，默认 `\n` |
| `paragraph_summary` | bool | 是否生成段落摘要 |
| `paragraph_summary_model` | str | 用于摘要生成的 LLM 模型 |
| `paragraph_summary_api_key` | str | 摘要生成 API 密钥 |
| `rerank_model` | str | 通义千问 rerank 模型名称（如 `gte-rerank`） |
| `rerank_api_key` | str | rerank API 密钥 |

### RAGChatAgent 参数
| 参数 | 类型 | 说明 |
|------|------|------|
| `retriever` | Knowledge_FAISS | 知识库实例 |
| `model` | str | 对话 LLM 模型名称（如 `qwen-max`） |
| `base_url` | str | API 基础地址（DashScope 兼容模式） |
| `api_key` | str | LLM API 密钥 |
| `use_HyDE` | bool | 是否使用 HyDE 检索模式 |
| `k` | int | 最终返回的文档数量 |
| `use_hybrid` | bool | 是否同时检索原文与摘要 |
| `min_score` | float | 重排序分数阈值 |
| `instruct` | str | rerank 模型指令（默认通用） |
| `max_retry` | int | rerank API 调用最大重试次数 |
| `sqllite_db_path` | str | 对话记忆 SQLite 数据库路径 |
| `checkpoint_id` | str | 对话记忆标识（留空自动生成） |

## 📁 文件结构

```
.
├── Knowledge_FAISS.py          # 知识库构建与管理类
├── AugmentedChat.py             # 对话代理类（集成检索工具）
├── RAG_Gradio.py                # Gradio 前端界面
├── config.toml                   # 知识库构建配置文件示例
├── requirements.txt              # 依赖库列表
├── README.md                     # 本文档
```

## ⚠️ 注意事项

**DashScope 服务**：嵌入模型和 rerank 模型需要 DashScope 支持，请确认账号有相应权限。

## 📄 项目来源：
本项目数据源自[此处](https://github.com/yanqiangmiffy/Chinese-LangChain)