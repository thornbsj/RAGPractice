import gradio as gr
from Knowledge_FAISS import Knowledge_FAISS
from AugmentedChat import RAGChatAgent
from typing import Optional

class RAGChatUI:
    def __init__(self):
        self.agent: Optional[RAGChatAgent] = None
        
        with gr.Blocks(title="RAG", theme=gr.themes.Soft()) as self.demo:
            
            with gr.Row():
                with gr.Column(scale=1):
                    self.model_name = gr.Textbox(
                        value="qwen3-max",
                        label="🤖 模型名称",
                        interactive=True
                    )
                    self.base_url = gr.Textbox(
                        value="https://dashscope.aliyuncs.com/compatible-mode/v1",
                        label="🛜 API 基础地址",
                        interactive=True
                    )
                    self.api_key = gr.Textbox(
                        value="sk-xxxxx",
                        label="🗝️ 秘钥",
                        interactive=True
                    )
                    self.use_HyDE = gr.Checkbox(
                        value=False,
                        label="📄 是否使用假设性文档进行检索",
                        interactive=True
                    )

                    self.k = gr.Textbox(
                        value=5,
                        label="最多检索数量",
                        interactive=True
                    )

                    self.min_score = gr.Textbox(
                        value=0.5,
                        label="能够给模型的文档所需要达到的最小分数（小数）",
                        interactive=True
                    )

                    self.sqllite_db_path= gr.Textbox(
                        value="./db_for_memory.db",
                        label="🔢 （对话历史）数据库位置",
                        interactive=True
                    )

                    self.knowledge_position= gr.Textbox(
                        value="./kb_with_summary_dict",
                        label="💡 知识库位置",
                        interactive=True
                    )
                # 对话区域
                with gr.Column(scale=2):
                    gr.Markdown("# 对话区")
                    self.chatbot = gr.Chatbot(label="🗨️对话历史", height=500)
                    with gr.Row():
                        self.msg = gr.Textbox(
                            scale=4,
                            show_label=False,
                            placeholder="输入你的问题...",
                            interactive=False
                        )
                        self.send_btn = gr.Button("发送", scale=1, variant="primary",interactive=False)
                        self.use_Hybrid = gr.Checkbox(True,label="使用原文与总结混合检索", scale=1, interactive=True)
                    gr.Markdown("对话历史ID，不填则会生成一个")
                    self.checkpoint_display = gr.Textbox(
                        label="checkpoint_id",
                        value=None if self.agent is None else self.agent.checkpoint_id,
                        interactive=True
                    )
                    self.start_btn = gr.Button("新建对话")

                # 检索信息展示
                with gr.Column(scale=1):
                    self.retrieve_param = gr.Textbox(
                        label="🔍 检索参数 (query)",
                        lines=4,
                        interactive=False
                    )
                    self.retrieve_result = gr.Textbox(
                        label="📄 检索结果",
                        lines=6,
                    )


            # 绑定发送事件
            self.send_btn.click(
                fn=self.respond,
                inputs=[self.msg, self.chatbot, self.use_Hybrid],
                outputs=[self.chatbot, self.retrieve_param, self.retrieve_result, self.msg]
            )

            # 回车键同样触发
            self.msg.submit(
                fn=self.respond,
                inputs=[self.msg, self.chatbot, self.use_Hybrid],
                outputs=[self.chatbot, self.retrieve_param, self.retrieve_result, self.msg]
            )

            self.start_btn.click(
                fn=self.create_agent,
                inputs=[
                    self.model_name,
                    self.base_url,
                    self.api_key,
                    self.use_Hybrid,
                    self.use_HyDE,
                    self.k,
                    self.min_score,
                    self.sqllite_db_path,
                    self.checkpoint_display
                ],
                outputs=[
                    self.model_name,
                    self.base_url,
                    self.api_key,
                    self.use_HyDE,
                    self.k,
                    self.min_score,
                    self.sqllite_db_path,
                    self.knowledge_position,
                    self.checkpoint_display,
                    self.start_btn,
                    self.send_btn,
                    self.msg
                ]
            )




    def create_agent(self,
                    model,
                    base_url,
                    api_key,
                    use_hybrid,
                    use_HyDE,
                    k,
                    min_score,
                    sqllite_db_path,
                    checkpoint_display
                     ):
        kb = Knowledge_FAISS.load(self.knowledge_position.value)
        kwargs = {
            "retriever": kb,
            "model":model,
            "base_url":base_url,
            "api_key":api_key,
            "use_hybrid":use_hybrid,
            "use_HyDE": use_HyDE,
            "k": int(k),
            "min_score": float(min_score),
            "sqllite_db_path": sqllite_db_path
        }

        if checkpoint_display is not None and len(checkpoint_display.strip())>0:
            kwargs['checkpoint_id'] = checkpoint_display.strip()
        else:
            kwargs['checkpoint_id'] = None

        RAG_Agent = RAGChatAgent(**kwargs)
        self.agent = RAG_Agent
        
        res =  [gr.update(interactive=False) for _ in range(8)] #除了use_Hybrid以外的其他组件
        res +=[gr.update(interactive=False,value=self.agent.checkpoint_id)] + [gr.update(interactive=False)] #checkpoint_id+新建对话组件（禁用）
        res +=[gr.update(interactive=True) for _ in range(2)] # 发送组件(2个)

        return res

    def respond(self, message, chat_history, use_hybrid):
        """处理用户输入，更新聊天历史和右侧检索信息"""
        try:
            self.agent.use_hybrid = use_hybrid
            answer = self.agent.chat(message)
            chat_history.append((message, answer))

            last_query = self.agent.last_query
            last_results = self.agent.last_results

            # 如果检索结果为空，可显示提示
            if not last_results:
                last_results = "本次对话未调用检索工具"

            return chat_history , last_query, last_results, ""
        except Exception as e:
            error_msg = f"对话出错：{str(e)}"
            print(e)
            chat_history.append((message, error_msg))
            return chat_history, "", "", ""

if __name__ == "__main__":
    demo = RAGChatUI()
    demo.demo.launch()