"""
华住 AI 智能助手 - Gradio 4.44.1 兼容版
"""
import os
import json
import gradio as gr

import config
from modules.chat_manager import create_chat_manager
from modules.tools import call_tool, TOOLS_REGISTRY
from modules.agent import detect_intent, extract_params_from_message

_rag = None

CSS = """
footer { display: none !important; }
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
#chatbot { border-radius: 12px !important; }
#send-btn { background: #0C447C !important; color: white !important; border-radius: 24px !important; border: none !important; }
#clear-btn { border-radius: 24px !important; border: 1.5px solid #B5D4F4 !important; color: #185FA5 !important; }
#tool-log textarea { font-size: 11px !important; font-family: Consolas, monospace !important; background: #F5F8FC !important; color: #4A6FA5 !important; }
"""

QUICK_QUESTIONS = [
    "全季酒店几点可以入住和退房？",
    "帮我查上海全季酒店的房价，要高楼层",
    "上海天气怎么样，需要带伞吗？",
    "酒店附近有地铁站吗？",
]


def get_rag():
    global _rag
    if _rag is None:
        try:
            from modules.rag import HotelRAG
            _rag = HotelRAG(
                embedding_model_path=config.EMBEDDING_MODEL_PATH,
                faiss_index_path=config.FAISS_INDEX_PATH
            )
            _rag.load_index()
            print("[App] RAG加载成功")
        except Exception as e:
            print(f"[App] RAG加载失败: {e}")
    return _rag


def rule_based_reply(user_message, tool_results, rag_context):
    parts = ["您好！感谢您咨询华住酒店。\n\n"]

    if "get_weather" in tool_results:
        w = tool_results["get_weather"].get("result", {})
        if w:
            parts.append(
                f"**🌤 {w.get('city','')}天气**\n"
                f"天气：{w.get('weather','')}，"
                f"气温：{w.get('temp_low','')}~{w.get('temp_high','')}°C，"
                f"{w.get('wind','')}\n"
            )
            for s in w.get("suggestions", []):
                parts.append(f"💡 {s}\n")
            parts.append("\n")

    if "search_room_price" in tool_results:
        r = tool_results["search_room_price"].get("result", {})
        rooms = r.get("rooms", [])
        if rooms:
            parts.append(f"**🏨 {r.get('hotel_name','酒店')}**\n\n")
            for i, room in enumerate(rooms[:3]):
                rec = " ⭐ 推荐" if i == 0 else ""
                parts.append(
                    f"**{room['room_type']}**{rec}\n"
                    f"楼层：{room['floors']} | 面积：{room['size']}\n"
                    f"特色：{'、'.join(room['tags'][:3])}\n"
                    f"价格：¥{room['price']}/晚（会员价 ¥{room['member_price']}）\n\n"
                )
            parts.append(f"> {r.get('note','以上价格仅供参考')}\n\n")

    if "search_nearby_poi" in tool_results:
        p = tool_results["search_nearby_poi"].get("result", {})
        pois = p.get("pois", {})
        if pois:
            parts.append("**📍 酒店周边**\n")
            for poi_type, items in pois.items():
                parts.append(f"- {poi_type}：{' | '.join(items[:3])}\n")
            parts.append("\n")

    if rag_context and rag_context != "（未检索到相关信息）":
        parts.append(f"**📚 相关政策**\n{rag_context[:400]}\n\n")

    if len(parts) == 1:
        msg = user_message
        if any(k in msg for k in ["入住", "退房", "几点", "时间"]):
            parts.append(
                "全季酒店**标准入住时间为下午14:00，退房时间为中午12:00**。\n\n"
                "如需提前入住或延迟退房，可提前联系门店前台安排，视房态情况处理。\n"
            )
        elif any(k in msg for k in ["早餐", "吃饭", "餐"]):
            parts.append(
                "**全季酒店**部分房型含早餐，早餐时间07:00~10:00，自助形式，单独购买48元/位。\n\n"
                "**汉庭酒店**标准房型不含早餐，可单独购买，约28~38元/位。\n"
            )
        elif any(k in msg for k in ["会员", "积分", "华住会", "H Rewards"]):
            parts.append(
                "华住会员体系（H Rewards）**注册即享会员价**，通常比公开价低5%~10%。\n\n"
                "积分规则：每消费1元积1分，100积分=1元消费券，可抵扣房费。\n"
                "积分有效期3年，可通过华住会APP查看和兑换。\n"
            )
        elif any(k in msg for k in ["宠物", "猫", "狗", "带宠"]):
            parts.append(
                "华住大多数门店**暂不接受宠物入住**。\n\n"
                "部分全季和漫心门店设有宠物友好房间，需提前致电门店确认，"
                "并支付100~300元清洁费。\n\n"
                "建议预订时在备注栏说明宠物情况，或直接致电门店确认。\n"
            )
        elif any(k in msg for k in ["押金", "预授权", "担保"]):
            parts.append(
                "华住酒店入住需缴纳押金：\n\n"
                "- 全季/汉庭：**100~200元**\n"
                "- 桔子：200~300元\n"
                "- 漫心：300~500元\n\n"
                "刷卡支付可预授权，退房后**3~7个工作日**解冻返还。\n"
            )
        elif any(k in msg for k in ["停车", "车位", "泊车"]):
            parts.append(
                "华住大部分门店提供停车服务：\n\n"
                "- 市中心门店：约**20~50元/天**\n"
                "- 部分门店对会员提供停车优惠或免费停车\n\n"
                "建议提前致电门店确认车位情况，或在华住会APP查看门店详情。\n"
            )
        elif any(k in msg for k in ["退", "取消", "退订", "改签"]):
            parts.append(
                "华住官方渠道预订退改政策：\n\n"
                "- 普通房型：**入住前24小时可免费取消**\n"
                "- 特价/不可退房型：不支持退款，请预订时留意\n\n"
                "如遇特殊情况（航班取消等），可联系门店说明情况协商处理。\n"
                "客服热线：**400-820-3333**\n"
            )
        elif any(k in msg for k in ["wifi", "网络", "上网", "WIFI"]):
            parts.append(
                "华住旗下全部酒店提供**免费WIFI**，覆盖所有客房和公共区域。\n\n"
                "连接方式：选择酒店WIFI名称，输入房间号和姓名即可登录。\n"
                "网速通常在20~100Mbps，满足日常办公需求。\n"
            )
        elif any(k in msg for k in ["发票", "报销", "税"]):
            parts.append(
                "华住酒店支持开具**电子增值税普通发票**：\n\n"
                "- 入住时提供税号，前台协助开具\n"
                "- 或通过华住会APP自助开票\n"
                "- 开具后不可更改，请确认信息后再申请\n"
            )
        else:
            parts.append(
                "我可以帮您查询以下内容：\n\n"
                "🏷 **房价查询** — 「帮我查上海全季的房价，高楼层」\n"
                "🌤 **天气查询** — 「上海天气怎么样」\n"
                "📍 **周边交通** — 「酒店附近有地铁吗」\n"
                "📋 **政策咨询** — 入住退房时间、会员积分、早餐押金、退改政策等\n\n"
                "请告诉我您需要了解什么？\n"
            )

    parts.append("\n如有其他问题，随时欢迎咨询！")
    return "".join(parts)


def chat(user_message, chat_history, state):
    if not user_message or not user_message.strip():
        return chat_history, state, ""

    try:
        state.add_user_message(user_message)
    except Exception:
        pass

    tool_results = {}
    tool_log_parts = []

    try:
        intents, tools_to_call = detect_intent(user_message)
        for tool_name in tools_to_call:
            try:
                params = extract_params_from_message(user_message, tool_name)
                result = call_tool(tool_name, **params)
                tool_results[tool_name] = result
                tool_log_parts.append(
                    f"⚙️ 工具：{tool_name}\n"
                    f"参数：{json.dumps(params, ensure_ascii=False)}\n"
                    f"结果：{json.dumps(result.get('result',{}), ensure_ascii=False)[:250]}"
                )
            except Exception as e:
                tool_log_parts.append(f"⚠️ 工具 {tool_name} 失败: {e}")
    except Exception as e:
        tool_log_parts.append(f"⚠️ 意图识别失败: {e}")

    rag_context = ""
    try:
        rag = get_rag()
        if rag:
            rag_results = rag.retrieve(user_message, top_k=3)
            rag_context = rag.format_context(rag_results)
            if rag_results:
                sources = list(set([s for _, _, s in rag_results]))
                tool_log_parts.append(
                    f"📚 RAG检索：命中 {len(rag_results)} 条\n来源：{', '.join(sources)}"
                )
    except Exception as e:
        tool_log_parts.append(f"⚠️ RAG检索失败: {e}")

    try:
        ai_reply = rule_based_reply(user_message, tool_results, rag_context)
    except Exception as e:
        ai_reply = f"抱歉，遇到错误：{e}\n请重试或换个问法。"

    try:
        state.add_assistant_message(ai_reply)
    except Exception:
        pass

    chat_history.append([user_message, ai_reply])
    log_str = "\n\n────────\n\n".join(tool_log_parts) if tool_log_parts else "（本轮未调用工具，使用知识库回答）"

    return chat_history, state, log_str


def build_ui():
    with gr.Blocks(
        title="华住 AI 智能助手",
        theme=gr.themes.Soft(),
        css=CSS
    ) as demo:

        gr.HTML("""
        <div style="background:linear-gradient(135deg,#0C447C,#378ADD);
                    border-radius:14px;padding:16px 24px;margin-bottom:12px;
                    display:flex;align-items:center;gap:14px;
                    box-shadow:0 4px 20px rgba(12,68,124,0.2);">
          <div style="background:rgba(255,255,255,0.2);border-radius:12px;
                      width:46px;height:46px;display:flex;align-items:center;
                      justify-content:center;font-size:22px;flex-shrink:0;">🏨</div>
          <div style="flex:1;">
            <div style="color:white;font-size:19px;font-weight:600;">华住 AI 智能助手</div>
            <div style="color:rgba(255,255,255,0.75);font-size:12px;margin-top:3px;">
              全季 · 汉庭 · 桔子 · 漫心 &nbsp;|&nbsp; 智能问答 · Tool Calling · RAG检索
            </div>
          </div>
          <div style="background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.3);
                      border-radius:20px;padding:5px 14px;color:white;font-size:12px;">
            <span style="display:inline-block;width:7px;height:7px;border-radius:50%;
                         background:#5DCAA5;margin-right:5px;vertical-align:middle;"></span>
            系统在线
          </div>
        </div>
        """)

        gr.HTML("""
        <div style="padding:10px 14px;background:white;border-radius:10px;
                    border:1px solid #E2EAF4;margin-bottom:10px;">
          <div style="font-size:12px;color:#8899BB;margin-bottom:6px;">💬 快捷问题</div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;">
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">全季几点入住？</span>
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">查上海全季房价</span>
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">上海天气怎么样</span>
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">会员积分怎么用</span>
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">有没有早餐</span>
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">能带宠物入住吗</span>
            <span style="padding:4px 12px;border:1px solid #B5D4F4;border-radius:20px;
                         font-size:12px;color:#185FA5;background:white;">退订政策是什么</span>
          </div>
        </div>
        """)

        state = gr.State(create_chat_manager)

        with gr.Row():
            with gr.Column(scale=3):

                chatbot = gr.Chatbot(
                    elem_id="chatbot",
                    height=460,
                    show_label=False,
                    bubble_full_width=False,
                    show_copy_button=True,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        placeholder="请输入问题，如：帮我查上海全季的房价，要高楼层安静的...",
                        lines=1,
                        scale=5,
                        show_label=False,
                        container=False,
                    )
                    send_btn = gr.Button(
                        "📤 发送",
                        elem_id="send-btn",
                        variant="primary",
                        scale=1,
                        min_width=90
                    )
                    clear_btn = gr.Button(
                        "🗑 清空",
                        elem_id="clear-btn",
                        scale=1,
                        min_width=80
                    )

                gr.Markdown("**快速填入：**")
                with gr.Row():
                    for q in QUICK_QUESTIONS:
                        btn = gr.Button(q, size="sm")
                        btn.click(fn=lambda x=q: x, outputs=msg_input)

                with gr.Accordion("🎤 语音输入", open=False):
                    audio_input = gr.Audio(
                        sources=["microphone", "upload"],
                        type="filepath",
                        label="录音或上传音频"
                    )
                    asr_btn = gr.Button("识别语音→文字", size="sm")
                    voice_result = gr.Textbox(
                        label="识别结果（可编辑后回车发送）",
                        lines=2,
                        interactive=True
                    )
                    tts_btn = gr.Button("AI最新回复→语音播报", size="sm")
                    audio_out = gr.Audio(label="AI语音", autoplay=True)

                with gr.Accordion("🖼 以图搜房", open=False):
                    gr.Markdown("上传喜欢的客房风格图片，AI用CLIP匹配最相似房型")
                    image_input = gr.Image(type="pil", label="参考图片", height=180)
                    img_btn = gr.Button("🔍 搜索相似房型", variant="secondary")

            with gr.Column(scale=1):
                gr.Markdown("### ⚙️ Agent工具调用日志")
                tool_log = gr.Textbox(
                    elem_id="tool-log",
                    label="",
                    lines=18,
                    interactive=False,
                    placeholder="等待工具调用...\n\n询问房价、天气、交通时\n这里会显示实时调用详情"
                )
                gr.Markdown("### 👤 用户画像")
                profile_json = gr.JSON(label="", value={})

        # ---- 事件绑定 ----

        def on_send(msg, history, state_val):
            try:
                h, s, log = chat(msg, history, state_val)
                profile = s.user_profile.to_dict()
                return h, s, log, profile, ""
            except Exception as e:
                history.append([msg, f"❌ 错误：{e}"])
                return history, state_val, str(e), {}, ""

        send_btn.click(
            fn=on_send,
            inputs=[msg_input, chatbot, state],
            outputs=[chatbot, state, tool_log, profile_json, msg_input]
        )
        msg_input.submit(
            fn=on_send,
            inputs=[msg_input, chatbot, state],
            outputs=[chatbot, state, tool_log, profile_json, msg_input]
        )

        def do_asr(audio_path):
            if not audio_path:
                return "请先录音"
            try:
                from modules.voice import get_voice_manager
                result = get_voice_manager().process_voice_input(audio_path)
                return result.get("text", "识别失败")
            except Exception as e:
                return f"语音模块未就绪，请先: pip install openai-whisper\n错误：{e}"

        asr_btn.click(fn=do_asr, inputs=[audio_input], outputs=[voice_result])
        voice_result.submit(
            fn=on_send,
            inputs=[voice_result, chatbot, state],
            outputs=[chatbot, state, tool_log, profile_json, voice_result]
        )

        def do_tts(history):
            if not history:
                return None
            try:
                from modules.voice import get_voice_manager
                return get_voice_manager().generate_voice_reply(history[-1][1] or "")
            except Exception as e:
                print(f"TTS失败: {e}")
                return None

        tts_btn.click(fn=do_tts, inputs=[chatbot], outputs=[audio_out])

        def do_img_search(img, history, state_val):
            if img is None:
                return history, state_val, "请先上传图片", {}
            try:
                from modules.clip_search import CLIPRoomSearch
                searcher = CLIPRoomSearch()
                results = searcher.search_by_image(img, top_k=3)
                reply = searcher.format_result(results)
                history.append(["（上传图片以图搜房）", reply])
                return history, state_val, "CLIP图片匹配完成", {}
            except Exception as e:
                reply = f"CLIP模块未就绪，请先安装：\npip install git+https://github.com/openai/CLIP.git\n\n错误：{e}"
                history.append(["（以图搜房）", reply])
                return history, state_val, str(e), {}

        img_btn.click(
            fn=do_img_search,
            inputs=[image_input, chatbot, state],
            outputs=[chatbot, state, tool_log, profile_json]
        )

        def clear_all(state_val):
            state_val.clear()
            return [], state_val, "", {}, None

        clear_btn.click(
            fn=clear_all,
            inputs=[state],
            outputs=[chatbot, state, tool_log, profile_json, image_input]
        )

    return demo


if __name__ == "__main__":
    print("=" * 50)
    print("  华住 AI 智能助手 启动中...")
    print(f"  Gradio 版本: {gr.__version__}")
    print(f"  模型: {config.LLM_MODEL_PATH}")
    print("=" * 50)

    demo = build_ui()
    demo.launch(
        server_port=config.GRADIO_PORT,
        share=config.GRADIO_SHARE,
        show_error=True
    )
