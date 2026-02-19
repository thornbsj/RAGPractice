import logging
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Literal, Optional, Tuple, Dict
import pandas as pd
import concurrent.futures
import threading
from itertools import islice
from datetime import datetime

from pathlib import Path
import json
import argparse
import tomli as tomllib

import dashscope
from http import HTTPStatus

class Knowledge_FAISS:
    # 暂时不支持多向量表征
    """
    知识库管理类：负责从DataFrame加载文档，分块、向量化并存储。
    当前版本仅支持单向量表征

    Args:
            model: 自定义嵌入模型
            base_url: OpenAI格式支持的base_url 暂时不用，因为我要用Dashscope
            api_key: 嵌入模型的api_key
            split_method: 分块策略
                - "recursive": 递归字符分割，按chunk_size/chunk_overlap切块 注：RecursiveCharacterTextSplitter实际上也倾向于优先使用按自然段落分割
                - "paragraph": 按自然段落分割，可指定分隔符，支持段落总结
                - "row": 每行作为一个完整文档，不分割
            chunk_size: 块大小（字符数或token数，取决于分割器），recursive模式下必填
            chunk_overlap: 块重叠大小
            paragraph_separator: 段落分割符，paragraph模式下使用，默认"\n"
            paragraph_summary: 仅paragraph模式下生效，是否为每个自然段生成摘要并存储
    """
    def __init__(self
                 ,model: str
                 ,api_key: str
                 ,split_method:Literal["recursive", "paragraph", "row"]
                 ,chunk_size:Optional[int] = None
                 ,chunk_overlap:Optional[int] = None
                 ,paragraph_separator:Optional[str] = "\n"
                 ,paragraph_summary:bool = False #按照自然段落切片时，是否要进行段落总结
                 ,paragraph_summary_model: Optional[str] = None
                 ,paragraph_summary_base_url: Optional[str] = None
                 ,paragraph_summary_api_key: Optional[str] = None
                 ,paragraph_summary_prompt: Optional[str] = None
                 ,rerank_model: Optional[str] = None
                 ,rerank_api_key: Optional[str] = None
                ):
        
        self.model = model
        self.api_key = api_key
        self.embeddings: DashScopeEmbeddings = DashScopeEmbeddings(
            model=self.model,
            dashscope_api_key=self.api_key
        )
        self.vectorstore: Optional[FAISS] = None
        self.split_method: Literal["recursive", "paragraph", "row"] = split_method
        self.chunk_size:Optional[int] = chunk_size
        self.chunk_overlap:Optional[int] = chunk_overlap
        self.paragraph_separator:Optional[str] = paragraph_separator
        self.paragraph_summary: bool = paragraph_summary
        self.paragraph_summary_model: Optional[str] = paragraph_summary_model
        self.paragraph_summary_api_key: Optional[str] = paragraph_summary_api_key
        self.paragraph_summary_base_url: Optional[str] = paragraph_summary_base_url
        self.paragraph_summary_prompt: Optional[str] = (
            "你是一个专业的文本摘要助手。请对以下中文段落生成一个简洁、准确的摘要，概括其主要内容和关键信息。\n"
            "要求：\n"
            "- 摘要应突出核心要点，避免冗余和细节；\n"
            "- 语言流畅、客观，保持原文主旨；\n"
            "- 长度适中，通常不超过200字。\n\n"
            "段落内容：\n{paragraph}"
        )# 段落总结的提示词模板

        self.rerank_model = rerank_model
        self.rerank_api_key = rerank_api_key

        if paragraph_summary_prompt and len(paragraph_summary_prompt)>0:
            self.paragraph_summary_prompt = paragraph_summary_prompt

        # 日志与错误记录
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            handler = logging.FileHandler('log.txt',encoding="utf-8")
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        self.summary_dict: Dict[int, str] = {}
        self.error_df = pd.DataFrame(columns=["row_id", "function_name", "failed_reason"])
        self._lock = threading.Lock()
        
    def store_from_pandas(self,df: pd.DataFrame,text_column: str,metadata_columns: List[str],**kwargs):
        """
        从Pandas DataFrame加载文档，按指定方法分块并存储到向量数据库。
        
        Args:
        df: 包含文本数据的DataFrame
        text_column: DataFrame中待处理文本的列名
        metadata_columns: 可选，给到每个段落的元数据; 注意：generated_summary是关键字，会作为模型生成的摘要的键，不要作为DataFrame原始的列
        **kwargs: 传递给vectorstore.add_documents的额外参数
        """
        if text_column not in df.columns:
            raise ValueError(f"DataFrame缺少文本列: '{text_column}'")
    
        documents: List[Document] = []
        self.error_df = pd.DataFrame(columns=["row_id", "function_name", "failed_reason"])

        raw_texts: List[str] = []
        metadatas: List[dict] = []

        for idx, row in df.iterrows():
            text = row[text_column]
            # 构建当前行的全局metadata
            if len(metadata_columns)>0:
                base_metadata = {col: row[col] for col in metadata_columns if col in row}
            else:
                base_metadata = {}
    
            if self.split_method == "recursive":
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                raw_texts.extend(splitter.split_text(text=text))

            elif self.split_method == "paragraph":
                raw_paragraphs = text.split(self.paragraph_separator)
                raw_paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]
                raw_texts.extend(raw_paragraphs)
    
            elif self.split_method == "row":
                raw_texts.append(text)

            metadatas.append(base_metadata.copy())

        if self.paragraph_summary:
            summmaries = self.generate_summaries(raw_texts,batch_size=10)
            if len(summmaries) != len(raw_texts):
                raise ValueError("错误：总结生成时出现了重复或缺失")
            for i,summury in enumerate(summmaries):
                if len(summury.strip())==0:
                    continue
                metadatas[i]["generated_summary"] = summury
        
        for i,x in enumerate(raw_texts):
            doc = Document(page_content=x, metadata=metadatas[i])
            documents.append(doc)

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(
                documents, self.embeddings
            )
        else:
            self.vectorstore.add_documents(documents, **kwargs)


    def generate_summaries(
        self,
        texts: List[dict],
        batch_size: int = 3
    ) -> List[Optional[str]]:
        """
        为文本生成摘要。
        使用线程池并发处理，batch_size 控制最大并发数。
        记录错误到 self.error_df。
        返回添加了摘要列的DataFrame副本。
        """
        total = len(texts)
        summaries: List[Optional[str]] = [None] * total
    
        # 使用线程池并发执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as executor:
            future_to_index = {
                executor.submit(self._generate_summaries_safe, idx, text): idx
                for idx, text in enumerate(texts)
            }
    
            for future in concurrent.futures.as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    summary, error = future.result()  # 返回 (summary, error_info)
                    if error:
                        with self._lock:
                            self.error_df = pd.concat(
                                [
                                    self.error_df,
                                    pd.DataFrame([{
                                        "row_id": idx,
                                        "function_name": "generate_summaries",
                                        "failed_reason": str(error)
                                    }])
                                ],
                                ignore_index=True
                            )
                        summaries[idx] = ""
                    else:
                        summaries[idx] = summary
                except Exception as e:
                    with self._lock:
                        self.error_df = pd.concat(
                            [
                                self.error_df,
                                pd.DataFrame([{
                                    "row_id": idx,
                                    "function_name": "generate_summaries",
                                    "failed_reason": f"Unexpected error: {e}"
                                }])
                            ],
                            ignore_index=True
                        )
                    summaries[idx] = ""
    
        self.logger.info(f"摘要生成完成，成功 {total - len(self.error_df)} 行，失败 {len(self.error_df)} 行")
        return summaries
    
    def _generate_summaries_safe(self, idx: int, text: str) -> Tuple[str, Optional[Exception]]:
        """
        线程安全的摘要生成包装器，返回 (摘要, 异常对象)。如果成功，异常对象为 None。
        """
        try:
            summary = self._generate_summaries(text)
            self.logger.info(f"行 {idx} 摘要生成成功")
            return summary, None
        except Exception as e:
            self.logger.error(f"行 {idx} 摘要生成失败: {e}")
            return "", e
        
    def _generate_summaries(self,raw_paragraph:str) -> str:
        """
        调用 LLM 为单个段落生成摘要。
        """
        llm = ChatOpenAI(
            model=self.paragraph_summary_model,
            openai_api_key=self.paragraph_summary_api_key,
            openai_api_base=self.paragraph_summary_base_url,
            temperature=0.0,
        )

        prompt = PromptTemplate.from_template(self.paragraph_summary_prompt)
        chain = prompt | llm | StrOutputParser()

        try:
            if len(raw_paragraph)>200:
                summary = chain.invoke({"paragraph": raw_paragraph})
                return summary.strip()
            else:
                print(f"太短了，无须生成摘要")
                return ""
        except Exception as e:
            print(f"摘要生成失败: {e}")
            return ""
        
    def save_summary_to_vector(self,**kwargs):
        """
        将原本的metadata中“生成的摘要”作为向量库的一部分
        
        Args:
        **kwargs: 传递给vectorstore.add_documents的额外参数
        """
        summary_dict = {}
        for k,v in self.vectorstore.index_to_docstore_id.items():
            doc = self.vectorstore.docstore.search(v)
            current_dict = doc.metadata
            if "generated_summary" in current_dict.keys():
                summary_dict[k] = current_dict["generated_summary"]
                del current_dict["generated_summary"]
            doc.metadata["origin_ID"] = k
            doc.metadata["doc_type"] = "origin"
        keys = list(summary_dict.keys())
        batch_size = 10000
        for i in range(0,len(keys),batch_size):
            new_docs: List[Document] = []
            batch = list(islice(keys, i, i+batch_size))
            for k in batch:
                new_docs.append(
                    Document(
                        page_content = summary_dict[k],
                        metadata = {"origin_ID":k,"doc_type":"summary"}
                    )
                )
            self.vectorstore.add_documents(new_docs, **kwargs)

    def save_ID_summary_dict(self):
        # 这个方法是后续加的，为的是维护metadata中origin_ID和docstore_id的字典
        self.summary_dict = {}
        for k,v in self.vectorstore.index_to_docstore_id.items():
            doc = self.vectorstore.docstore.search(v)
            current_dict = doc.metadata
            if current_dict.get("origin_ID",None) is not None and current_dict.get("doc_type",None) == "origin":
                self.summary_dict[current_dict["origin_ID"]] = v
    
    def search_recall(
        self, 
        query: str, 
        k: int, 
        use_hybrid: bool
    ) -> List[Tuple[Document, float]]:
        """
        只检索原始文档（doc_type=origin 或无 doc_type 字段）。
        返回 (Document, score) 列表，按相似度降序排列。

        query: 输入
        k: 最相似的k个；应该比最终需要筛选的结果来的要大
        """
        if self.vectorstore is None:
            return []

        if use_hybrid:
            my_filter = {}
            k *= 2 #避免有“摘要和原文都进入其中，导致最后无法得到前k个”
            results = self.vectorstore.similarity_search_with_score(
                query=query,k=k,filter=my_filter
            )
        else:
            # 过滤：doc_type 为 origin 或字段不存在
            results_origin = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter={"doc_type": "origin"}
            )

            # 2) 获取所有候选结果（不带过滤条件），再筛选出缺少 doc_type 的文档
            results_all = self.vectorstore.similarity_search_with_score(
                query=query,
                k=k,
                filter={}
            )

            # 过滤：保留 metadata 中没有 "doc_type" 的文档
            results_missing_type = [
                (doc, score) for (doc, score) in results_all
                if not getattr(doc, "metadata", {}) or "doc_type" not in doc.metadata
            ]

            # 3) 合并结果（可按分数排序、或简单拼接）
            all_res = results_origin + results_missing_type
            results = sorted(all_res, key=lambda item: item[1], reverse=True)[:k]
        return results

    def search_rerank(
            self,
            query:str,
            candidates: List[Tuple[Document, float]],
            k: int,
            min_score: float = 0.5,
            instruct: Optional[str] = "Given a web search query, retrieve relevant passages that answer the query.",
            max_retry: int = 3
        ):
        """
        重排并精筛

        Args:
            query: 原始查询字符串
            candidates: 粗筛结果，每个元素为 (Document, similarity_score)
            k: 返回的最多文档数；若为 0 则返回所有满足 min_score 的结果
            min_score: 重排序分数阈值，只有分数 >= min_score 的文档才会返回
            instruct: 可选的指令文本，用于指导重排序（根据模型要求）
            max_retry: dashscope报错后最多重试几次

        Returns:
            精筛后的文档列表，每个元素为 (Document, rerank_score)，
            其中 Document 始终是原文文档（若原为摘要则替换为对应原文）
        """
        res:List[Tuple[str,float]] = []
        if not candidates:
            return res
        
        docs_text = [doc.page_content for doc,_ in candidates] #原文
        retry_times = max_retry
        Flag = True
        while Flag and retry_times>=0: #此处retry_times=0表示“可以重复0次，一遍过”
            try:
                resp = dashscope.TextReRank.call(
                    model=self.rerank_model,
                    query=query,
                    documents=docs_text,
                    top_n=k,
                    return_documents=True,
                    instruct=instruct,
                    api_key=self.rerank_api_key
                )
                if resp.status_code != HTTPStatus.OK:
                    raise ValueError("重排序返回错误: {resp.message}")
                else:
                    Flag = False
            except Exception as e:
                self.logger.error(f"重排序 API 调用失败: {e}")
                retry_times -= 1

        if Flag:
            return res
        else:
            results = resp.output.results
            reranked = {}
            for i in results:
                idx = i.index # 传入的candidates的下标
                score = i.relevance_score
                if score < min_score:
                    continue
                origin_doc, origin_score = candidates[idx]
                doc_type = origin_doc.metadata.get("doc_type","origin")
                if doc_type == "summary":
                    res_id = self._get_origin_document(origin_doc)
                else:
                    res_id = origin_doc.id
                reranked[res_id] = max(reranked.get(res_id,0),score) #防止summary和origin都被筛选中，此时使用最大的那个分数。

        sorted_items = sorted(reranked.items(), key=lambda item: item[1], reverse=True) #逆序排序
        if len(sorted_items)>k:
            sorted_items = sorted_items[:k]

        for (key,score) in sorted_items:
            res.append((self.vectorstore.docstore.search(key).page_content,score))

        return res

    def search_recall_than_rerank(
            self,
            query:str,
            k: int,
            use_hybrid: bool,
            min_score: float = 0.5,
            instruct: Optional[str] = "Given a web search query, retrieve relevant passages that answer the query.",
            max_retry: int = 3
        ):

        recall_result = self.search_recall(query=query,k=2*k,use_hybrid=use_hybrid)
        rerank_result = self.search_rerank(query=query,
                                           candidates=recall_result,
                                           k=k,min_score=min_score,instruct=instruct,max_retry=max_retry)
        
        return rerank_result

    def _get_origin_document(self,document:Document):
        origin_id = document.metadata.get("origin_ID",None)
        if origin_id is not None:
            origin_doc_id = self.summary_dict.get(origin_id,None)
            if origin_doc_id:
                return origin_doc_id
        return document.id

    def save(self, folder_path: str):
        """
        将当前知识库（向量库+配置）保存到指定文件夹。
        - 向量库使用 FAISS 的 save_local 保存为 index.faiss 和 index.pkl
        - 配置参数保存为 config.json
        - 错误记录保存为 errors.csv（如果非空）
        """
        folder = Path(folder_path)
        folder.mkdir(parents=True, exist_ok=True)

        if self.vectorstore:
            self.vectorstore.save_local(str(folder), index_name="index")
        else:
            self.logger.warning("vectorstore 为空，未保存向量库")

        mapping_path = folder / "summary_dict.json"
        with open(mapping_path, "w", encoding="utf-8") as f:
            # 键可能是 int，JSON 要求键为字符串，转换一下
            serializable = {str(k): v for k, v in self.summary_dict.items()}
            json.dump(serializable, f, ensure_ascii=False, indent=2)

        config = {}
        exclude_keys = {'embeddings', 'vectorstore', 'logger', '_lock', 'error_df','summary_dict'}
        for key, value in self.__dict__.items():
            if key in exclude_keys:
                continue
            try:
                json.dumps(value)
                config[key] = value
            except TypeError:
                self.logger.warning(f"配置项 {key} 不可序列化，已跳过")

        config_path = folder / "config.json"
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, indent=2)

        if not self.error_df.empty:
            error_path = folder / "errors.csv"
            self.error_df.to_csv(error_path, index=False, encoding="utf-8")
            self.logger.info(f"错误记录已保存至 {error_path}")

        self.logger.info(f"知识库已保存至 {folder_path}")

    @classmethod
    def load(cls, folder_path: str, **kwargs):
        """
        从文件夹加载知识库和配置，返回 Knowledge_FAISS 实例。
        注意：FAISS 加载需要 allow_dangerous_deserialization=True，请确保数据来源可信。
        
        Args:
            folder_path: 保存时使用的文件夹路径
            **kwargs: 可覆盖配置文件中的参数
        """
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"文件夹不存在: {folder_path}")

        config_path = folder / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_path}")

        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

        # 不覆盖配置
        # config.update(kwargs)

        instance = cls(**config)

        # 加载向量库
        if (folder / "index.faiss").exists():
            # 注意：FAISS load_local 需要允许反序列化，请确保数据安全
            instance.vectorstore = FAISS.load_local(
                str(folder),
                instance.embeddings,
                index_name="index",
                allow_dangerous_deserialization=True
            )
        else:
            instance.logger.warning("未找到向量库文件，vectorstore 保持为 None")

        # 加载错误记录（如果存在）
        error_path = folder / "errors.csv"
        if error_path.exists():
            instance.error_df = pd.read_csv(error_path)

        # 加载 origin_to_doc_ids 映射
        mapping_path = folder / "summary_dict.json"
        if mapping_path.exists():
            with open(mapping_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            # 将键转回 int
            instance.summary_dict = {int(k): v for k, v in loaded.items()}
        else:
            instance.logger.warning("未找到 summary_dict.json，映射保持为空")

        return instance


def read_wiki_txt():
    parser = argparse.ArgumentParser(description="构建知识库")
    parser.add_argument("--config", type=str, required=True, help="TOML 配置文件路径")
    args = parser.parse_args()
    with open(args.config, "rb") as f:
        config = tomllib.load(f)

    # 提取各配置节
    kb_config = config.get("knowledge_base", {})
    data_config = config.get("data", {})
    output_config = config.get("output", {})


    kb = Knowledge_FAISS(**kb_config)
    # 断档重续
    iter_skip = 0
    current_begin = -999
    # kb = Knowledge_FAISS.load("./kb_output")

    # 读取数据
    with open("./wikibaike_passage_sub.txt",encoding="utf-8") as f:
        while True:
            current_begin += 1000
            # 从文件迭代器中读取最多 batch_size 行
            batch = list(islice(f, 1000))
            if not batch:          # 没有更多行时退出循环
                break

            if iter_skip>0:
                iter_skip -= 1
                continue
            try:
                df = pd.DataFrame({"raw_text":batch})

                text_column = data_config.get("text_column")
                if not text_column:
                    raise ValueError("配置文件中缺少 data.text_column")
                metadata_columns = data_config.get("metadata_columns", [])

                # 存储文档
                kb.store_from_pandas(
                    df=df,
                    text_column=text_column,
                    metadata_columns=metadata_columns,
                )

                # 保存
                
                output_folder = output_config.get("folder", "./knowledge_base")
                kb.save(output_folder)

                current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"{current_time} 知识库已保存到 {output_folder}")
            except Exception as e:
                kb.logger.info(f"{current_begin}以及后1000个文档保存失败！")

if __name__ == "__main__":
    read_wiki_txt() # Knowledge_FAISS.py --config config.toml
    # kb = Knowledge_FAISS.load("./kb_with_summary_dict")
    # res = kb.search_recall_than_rerank("寂静岭2 主角 姓名",5,True)
    # print(res)