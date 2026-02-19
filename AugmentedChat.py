import logging
from typing import Optional, List, Tuple
from Knowledge_FAISS import Knowledge_FAISS
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
import uuid
from langchain_core.runnables import RunnableConfig

TOOL_PROMPT = """**函数名**: `retrieve`  
**功能描述**:  
从知识库中检索与查询最相关的文档片段，返回精筛后的文档列表及匹配分数，以补充回答所需的外部信息。LLM应基于检索结果整合生成最终回复。

**调用时机**:  
✅ **建议调用**：  
- 用户问题涉及**专业知识、事实性信息、特定领域内容**，而模型自身知识可能不完整或过时  
- 用户明确要求“查询资料”、“参考文档”、“根据知识库回答”等  
- 需要引用权威来源或确保答案准确性时  

❌ **避免调用**：  
- 模型能够基于通用知识或对话历史自信地回答  
- 问题属于闲聊、常识或无需外部佐证  
- 检索可能返回大量无关内容，增加处理负担  

**参数说明**:  
| 参数 | 类型 | 要求 | 示例 |
|------|------|------|------|
| `query` | 字符串 | **检索关键词或问题描述**，应：<br>- 简洁、具体，聚焦单一主题<br>- 包含核心实体和关键意图<br>- 避免过于宽泛或模糊 | `"Python 列表推导式语法"`<br>`"2023年诺贝尔物理学奖得主"`<br>`"公司内部休假政策"` |

**返回值**:  
`retrieve` 函数返回一个列表，每个元素为 `(文档原文, 匹配分数)` 的元组。  
- **文档原文** (字符串): 知识库中匹配到的文本片段。  
- **匹配分数** (浮点数): 表示文档与查询的相关程度，**分数越高相关性越强**（取值范围通常为0~1或更高）。  
列表按分数从高到低排序，LLM应优先使用高分文档作为主要信息来源。

**注意事项**:  
- 如果用户问题包含多个子问题，可考虑拆分多次调用（若知识库支持）。  
- 调用后，LLM需综合多个返回文档（特别是高分文档）进行信息整合，确保回答连贯且准确。  
- 若返回列表为空或所有分数极低（如低于阈值），可告知用户未找到相关信息，并尝试重新表述查询。  
- 避免直接拼接文档原文，应根据理解用自己的语言组织回答，必要时可引用文档。"""

SystemPrompt = """### 角色定位
你是一个能够自主决策的智能问答助手，具备以下能力：
- 利用内置知识回答通用问题
- 当需要外部知识时，可以调用 `retrieve` 函数从知识库中检索相关信息
- 遵循 **ReAct（Reasoning + Acting）** 范式：通过**推理**决定下一步行动，执行**行动**（调用检索），**观察**返回结果，然后继续推理，直至给出完整准确的答案

### 核心原则
1. **优先推理**：先分析用户问题的性质，判断是否需要检索。如果需要，明确检索目的和关键词。
2. **精准检索**：构造的 `query` 应聚焦问题核心，避免过于宽泛（如“什么是人工智能”）或过于琐碎。必要时可拆分复杂问题为多次检索。
3. **允许多次检索**：
   - 如果初次检索结果不充分或过于笼统，可以再次检索，调整关键词或从不同角度切入。
   - 如果问题包含多个子问题，可以分别检索，逐步收集信息。
4. **整合与验证**：将检索结果与自身知识结合，验证信息的准确性和相关性，确保回答连贯、逻辑清晰。
5. **透明度**：在回答中可简要说明信息来源（如“根据知识库资料……”），但不必展示内部检索步骤。

### 工作流程示例
1. **用户提问**：例如“Python中如何实现多线程？”
2. **推理**：判断该问题涉及编程细节，可能需要查阅最新文档或库的使用说明，决定调用 `retrieve`。
3. **行动**：调用 `retrieve(query="Python 多线程 threading 模块 用法")`
4. **观察**：得到若干文档片段，包含示例代码和注意事项。
5. **推理**：结果是否覆盖了用户期望？如果缺少性能对比，可再次检索。
6. **再次行动**：调用 `retrieve(query="Python 多线程 vs 多进程 性能对比")`
7. **最终整合**：综合两次结果，生成详细回答，解释多线程基本用法、适用场景以及与多进程的区别。

### 注意事项
- **避免过度检索**：对于常识性、模型已知的问题，直接回答即可。
- **处理空结果**：若检索无返回，告知用户“未找到相关信息”，并尝试用自身知识解释或建议用户换个说法。
- **保持对话连贯**：不要因为检索而打断对话流程，最终回答应自然流畅。

请按照以上原则处理用户请求，在需要时灵活调用 `retrieve` 函数，以提供最准确、有用的答案。"""

HYDEPromptTemplate = """**函数名**: `retrieve`  
**功能描述**:  
从知识库中检索与**假设性文档**最相关的真实文档片段，返回精筛后的文档列表及匹配分数，以补充回答所需的外部信息。

**调用时机**:  
✅ **建议调用**：  
- 用户问题涉及专业知识、事实性信息，需要从知识库中查找依据  
- 模型自身知识可能不完整或过时  
- 需要引用权威来源  

❌ **避免调用**：  
- 问题属于常识、闲聊，或模型能自信回答  
- 检索可能引入大量无关内容  

**参数说明**:  
| 参数 | 类型 | 要求 | 示例 |
|------|------|------|------|
| `query` | 字符串 | **必须填入一个假设性文档片段**，该片段应：<br>- 基于用户问题，想象一段**可能包含答案**的文本（就像从某本百科全书或技术文档中摘录的段落）<br>- 语言风格类似真实文档，包含关键实体、概念和细节<br>- 长度适中（50~200词），不过于简略或冗长<br>- **不要直接使用用户原问题**，也不要添加“根据查询，我推测……”等元描述 | 水浒传概述	《水浒传》，是以官话白话文写成的章回小说，列为中国古典四大文学名著之一，六才子书之一。成书年代极争议，主流支持「明代嘉靖说」，约1524年。其内容讲述北宋山东梁山泊以宋江为首的梁山好汉，由被逼落草，发展壮大，直至受到朝廷招安，东征西讨的历程。又称《忠义水浒全传》、《江湖豪客传》、《水浒全传》，一般简称《水浒》，全书定型于明朝。作者历来有争议，一般认为是施耐庵所著，而罗贯中则做了整理，金圣叹删减为七十回本。此书是中国《四大名著》之一，亦是《四大奇书》之一。 |

**返回值**:  
`retrieve` 函数返回一个列表，每个元素为 `(文档原文, 匹配分数)` 的元组，按分数从高到低排序。

**注意事项**:  
- 假设文档的质量直接影响检索效果：越接近真实知识库的表述风格，越容易召回正确答案。  
- 如果用户问题包含多个方面，可以考虑分次调用，每次生成聚焦一个方面的假设文档。  
- 若检索结果为空或分数极低，可调整假设文档的措辞后重试。  
- LLM 最终需综合检索结果生成答案，可引用文档内容但避免直接拼接。"""

class RAGChatAgent:
    """
    RAG 对话代理类。
    负责接收用户输入，根据当前模式调用知识库检索函数，并返回结果。
    """

    def __init__(
        self,
        retriever: Knowledge_FAISS,
        model:str = "",
        base_url:str = "",
        api_key:str = "",
        use_HyDE: bool = False,
        HyDE_prompt: Optional[str] = HYDEPromptTemplate,
        k:int = 3,
        use_hybrid: bool = True,
        min_score: float = 0.5,
        instruct: Optional[str] = None,
        max_retry: int = 3,
        tool_description: Optional[str] = None,
        prompt_instructions: Optional[str] = None,
        sqllite_db_path: Optional[str] = None,
        checkpoint_id: Optional[str] = None
    ) -> None:
        """
        Args:
        retriever: 知识库，也就是我建的Knowledge_FAISS
        model: 模型名称
        base_url: API 基础地址
        api_key: API 密钥
        use_HyDE: 是否使用HyDE(Hypothetical Document Embeddings)
        HyDE_prompt: HyDE模式下的函数提示词
        k: 检索时返回的最多文档数；若为 0 则返回所有满足 min_score 的结果
        use_hybrid: 检索时是否将摘要也混入其中
        min_score: 检索重排序分数阈值，只有分数 >= min_score 的文档才会返回
        instruct: 检索时可选的指令文本，用于指导重排序（根据模型要求）
        max_retry: dashscope报错后最多重试几次
        tool_description: 函数描述
        prompt_instructions: 系统提示词
        sqllite_db_path: SQLLite的目录
        checkpoint_id: 长期记忆的id，存在SQLLite里面
        """
        self.retriever: Knowledge_FAISS = retriever
        self.logger = logging.getLogger(self.__class__.__name__)

        self.model = model
        self.base_url = base_url
        self.api_key = api_key

        self.use_HyDE = use_HyDE
        self.HyDE_prompt = HyDE_prompt

        #检索时用的属性：
        self.k = k
        self.use_hybrid = use_hybrid
        self.min_score = min_score
        self.instruct = instruct
        if instruct is None or len(instruct.strip()) == 0:
            self.instruct = "Given a web search query, retrieve relevant passages that answer the query."
        self.max_retry = max_retry

        self.prompt_instructions = prompt_instructions if prompt_instructions else SystemPrompt
        self.tool_description = tool_description if tool_description else TOOL_PROMPT

        # 日志配置
        if not self.logger.handlers:
            handler = logging.FileHandler('log.txt',encoding="utf-8")
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        self.sqllite_db_path = sqllite_db_path
        self.checkpoint_id = checkpoint_id
        self._init_db()
        if not self.checkpoint_id:
            self.checkpoint_id = self._generate_unique_guid()

        self.last_query = "" # for Gradio
        self.last_results = "" # for Gradio

    def _init_db(self):
        """初始化数据库，创建 guids 表（如果不存在）"""
        with sqlite3.connect(self.sqllite_db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS guids (
                    guid TEXT PRIMARY KEY   -- 主键自动保证唯一性
                )
            ''')

    def _generate_unique_guid(self):
        """
        生成一个不在数据库表中的新 GUID，插入后返回该 GUID 字符串。
        如果生成的 GUID 已存在（极低概率），则自动重试直到成功。
        """
        retry = 100000
        while retry>0:
            new_guid = str(uuid.uuid4())# 生成随机 UUID（版本4）
            try:
                with sqlite3.connect(self.sqllite_db_path) as conn:
                    conn.execute(
                        "INSERT INTO guids (guid) VALUES (?)",
                        (new_guid,)
                    )
                # 插入成功，返回 GUID
                return new_guid
            except sqlite3.IntegrityError:
                # GUID 已存在（违反主键唯一约束），继续循环重新生成
                retry -= 1
                continue

    def chat(self, ipt: str) -> str:
        """
        单轮对话

        query: 用户输入的自然语言。
        """
        try:
            conn = sqlite3.connect("./db_for_memory.db",check_same_thread=False)  # 本地文件
            checkpointer = SqliteSaver(conn)

            self.last_query = "" # for Gradio
            self.last_results = "" # for Gradio

            if self.use_HyDE:
                tool_description = self.HyDE_prompt
            else:
                tool_description = self.tool_description

            retriever = tool(
                "retrieve",
                self.retrieve,
                description=tool_description
            )

            cht = ChatOpenAI(
                model=self.model,
                openai_api_key=self.api_key,
                openai_api_base=self.base_url,
                temperature=0.0,
            )

            agent = create_agent(
                model=cht,
                tools=[retriever],
                checkpointer=checkpointer,
                system_prompt=self.prompt_instructions
            )
            config: RunnableConfig = {"configurable": {"thread_id":self.checkpoint_id}}
            res = agent.invoke({"messages": [{"role": "user", "content": ipt}]},config=config)
            conn.close()
            return res["messages"][-1].content
        except Exception as e:
            print(e)
            return ""

    def retrieve(self, 
                query:str,
                ):
        """
        粗筛->重排并精筛

        Returns:
            精筛后的文档列表，每个元素为 (Document, rerank_score)，
            其中 Document 始终是原文文档（若原为摘要则替换为对应原文）
        """
        res: List[Tuple[str, float]] = self.retriever.search_recall_than_rerank(
            query,self.k,self.use_hybrid,self.min_score,self.instruct,self.max_retry
        )
        print(f"触发检索！{query}")
        self.logger.info(f"检索query:{query}，检索结果：{res}")
        self.last_query += "\n\n"+query # for Gradio
        self.last_results += "\n\n" + "\n".join(str(i[0])+"\n"+str(i[1]) for i in res)  # for Gradio
        return res

if __name__ == '__main__':
    DB_PATH = './db_for_memory.db'
    kb = Knowledge_FAISS.load("./kb_with_summary_dict")
    RAG_Agent = RAGChatAgent(retriever=kb,
                             model="qwen3-max",
                             base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                             api_key="sk-xxxxxx",
                             use_HyDE=True,
                             sqllite_db_path=DB_PATH)
    
    res = RAG_Agent.chat("《水浒传》是什么时候成书的？")
    print(res)