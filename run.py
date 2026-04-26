"""
华住 AI 智能助手 - 正式版（简洁界面，无调试面板）
运行方式：python run.py
访问地址：http://127.0.0.1:7860（请用Chrome浏览器）
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, render_template_string
import config
from modules.tools import call_tool
from modules.agent import detect_intent, extract_params_from_message
from modules.chat_manager import create_chat_manager

app = Flask(__name__)
sessions = {}
_rag = None

def get_rag():
    global _rag
    if _rag is None:
        try:
            from modules.rag import HotelRAG
            _rag = HotelRAG(embedding_model_path=config.EMBEDDING_MODEL_PATH, faiss_index_path=config.FAISS_INDEX_PATH)
            _rag.load_index()
            print("[App] RAG加载成功")
        except Exception as e:
            print(f"[App] RAG加载失败: {e}")
    return _rag

def generate_reply(user_message, tool_results, rag_context):
    parts = ["您好！感谢您咨询华住酒店。\n\n"]
    if "get_weather" in tool_results:
        w = tool_results["get_weather"].get("result", {})
        if w:
            parts.append(f"🌤 **{w.get('city','')}天气**\n天气：{w.get('weather','')}，气温：{w.get('temp_low','')}~{w.get('temp_high','')}°C，{w.get('wind','')}\n")
            for s in w.get("suggestions", []): parts.append(f"💡 {s}\n")
            parts.append("\n")
    if "search_room_price" in tool_results:
        r = tool_results["search_room_price"].get("result", {})
        rooms = r.get("rooms", [])
        if rooms:
            parts.append(f"🏨 **{r.get('hotel_name','酒店')}**\n\n")
            for i, room in enumerate(rooms[:3]):
                rec = " ⭐推荐" if i == 0 else ""
                parts.append(f"**{room['room_type']}**{rec}\n楼层：{room['floors']} | 面积：{room['size']}\n特色：{'、'.join(room['tags'][:3])}\n价格：¥{room['price']}/晚（会员价 ¥{room['member_price']}）\n\n")
            parts.append(f"> {r.get('note','以上价格仅供参考')}\n\n")
    if "search_nearby_poi" in tool_results:
        p = tool_results["search_nearby_poi"].get("result", {})
        pois = p.get("pois", {})
        if pois:
            parts.append("📍 **酒店周边**\n")
            for poi_type, items in pois.items(): parts.append(f"- {poi_type}：{' | '.join(items[:3])}\n")
            parts.append("\n")
    if rag_context and rag_context != "（未检索到相关信息）":
        parts.append(f"📚 **相关政策**\n{rag_context[:400]}\n\n")
    if len(parts) == 1:
        msg = user_message
        if any(k in msg for k in ["入住","退房","几点","时间"]):
            parts.append("全季酒店**标准入住时间为下午14:00，退房时间为中午12:00**。\n\n如需提前入住或延迟退房，可提前联系门店前台安排。\n")
        elif any(k in msg for k in ["早餐","吃饭"]):
            parts.append("**全季酒店**部分房型含早餐，07:00~10:00，自助形式，单独购买48元/位。\n\n**汉庭酒店**不含早餐，可单独购买28~38元/位。\n")
        elif any(k in msg for k in ["会员","积分","华住会"]):
            parts.append("华住会员（H Rewards）**注册即享会员价**，比公开价低5%~10%。\n\n积分：消费1元积1分，100积分=1元消费券，有效期3年。\n")
        elif any(k in msg for k in ["宠物","猫","狗"]):
            parts.append("华住大多数门店**暂不接受宠物入住**。\n\n部分全季和漫心门店有宠物友好房间，需提前致电确认，并支付100~300元清洁费。\n")
        elif any(k in msg for k in ["停车","车位"]):
            parts.append("华住大部分门店提供停车服务，市中心约**20~50元/天**，部分门店会员可免费停车。\n")
        elif any(k in msg for k in ["退","取消","退订"]):
            parts.append("华住官方渠道预订：**入住前24小时可免费取消**。\n\n特价/不可退房型不支持退款。客服热线：**400-820-3333**\n")
        elif any(k in msg for k in ["wifi","网络","WIFI"]):
            parts.append("华住全部酒店提供**免费WIFI**，连接后输入房间号和姓名登录。\n")
        elif any(k in msg for k in ["发票","报销"]):
            parts.append("支持开具**电子增值税普通发票**，入住时提供税号由前台开具，或华住会APP自助开票。\n")
        elif any(k in msg for k in ["押金"]):
            parts.append("入住押金：全季/汉庭约**100~200元**，桔子200~300元，漫心300~500元。刷卡可预授权，退房后3~7个工作日解冻。\n")
        else:
            parts.append("我可以帮您查询：\n\n🏷 **房价查询** — 「帮我查上海全季的房价，高楼层」\n🌤 **天气查询** — 「上海天气怎么样」\n📍 **周边交通** — 「酒店附近有地铁吗」\n📋 **政策咨询** — 入住退房、会员积分、早餐押金、退改政策等\n\n请告诉我您需要了解什么？\n")
    parts.append("\n如有其他问题，随时欢迎咨询！")
    return "".join(parts)

HTML = r"""<!DOCTYPE html>
<html lang="zh">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>华住 AI 智能助手</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif;background:#EEF2F7;min-height:100vh}
.wrap{max-width:800px;margin:0 auto;padding:16px;display:flex;flex-direction:column;height:100vh}
.hdr{background:linear-gradient(135deg,#0C447C 0%,#185FA5 55%,#378ADD 100%);border-radius:16px;padding:16px 24px;display:flex;align-items:center;gap:14px;margin-bottom:12px;box-shadow:0 6px 24px rgba(12,68,124,0.28)}
.hdr-icon{background:rgba(255,255,255,0.2);border-radius:12px;width:48px;height:48px;display:flex;align-items:center;justify-content:center;font-size:24px;flex-shrink:0}
.hdr-name{color:white;font-size:19px;font-weight:600}
.hdr-sub{color:rgba(255,255,255,0.7);font-size:12px;margin-top:3px}
.hdr-badge{margin-left:auto;background:rgba(255,255,255,0.15);border:1px solid rgba(255,255,255,0.3);border-radius:20px;padding:5px 15px;color:white;font-size:12px;flex-shrink:0;display:flex;align-items:center;gap:6px}
.dot{width:7px;height:7px;border-radius:50%;background:#5DCAA5;flex-shrink:0;animation:glow 2s infinite}
@keyframes glow{0%,100%{opacity:1}50%{opacity:.5}}
.quick{background:white;border-radius:12px;border:1px solid #E2EAF4;padding:11px 15px;margin-bottom:12px;box-shadow:0 2px 8px rgba(12,68,124,0.04)}
.q-label{font-size:12px;color:#8899BB;margin-bottom:8px;font-weight:500}
.q-btns{display:flex;flex-wrap:wrap;gap:6px}
.qb{padding:5px 13px;border:1px solid #B5D4F4;border-radius:20px;font-size:12px;color:#185FA5;background:white;cursor:pointer;transition:.15s;user-select:none}
.qb:hover{background:#E6F1FB;border-color:#378ADD}
.msgs{flex:1;background:white;border-radius:16px;border:1px solid #E2EAF4;padding:18px 16px;overflow-y:auto;display:flex;flex-direction:column;gap:14px;box-shadow:0 2px 16px rgba(12,68,124,0.06)}
.row{display:flex;gap:10px;align-items:flex-end}
.row.user{flex-direction:row-reverse;align-self:flex-end;max-width:78%}
.row.bot{align-self:flex-start;max-width:85%}
.av{width:30px;height:30px;border-radius:50%;flex-shrink:0;display:flex;align-items:center;justify-content:center;font-size:13px;font-weight:600}
.av-bot{background:#E6F1FB;color:#0C447C;border:1.5px solid #B5D4F4}
.av-user{background:#EAF3DE;color:#27500A;border:1.5px solid #B5D4BE}
.bbl{padding:11px 15px;border-radius:16px;font-size:13.5px;line-height:1.7;word-break:break-word}
.bbl.bot{background:#F5F8FC;border:1px solid #E2EAF4;border-bottom-left-radius:4px;color:#1a1a2e}
.bbl.user{background:#0C447C;color:white;border-bottom-right-radius:4px;box-shadow:0 2px 8px rgba(12,68,124,0.25)}
.bbl strong{font-weight:600}
.welcome{text-align:center;padding:48px 20px;color:#8899BB;margin:auto}
.w-icon{font-size:48px;margin-bottom:14px}
.w-title{font-size:16px;font-weight:500;color:#4A6FA5;margin-bottom:8px}
.w-sub{font-size:13px;line-height:1.6}
.typing{display:flex;align-items:center;gap:5px;padding:4px 2px}
.typing i{width:8px;height:8px;border-radius:50%;background:#B5D4F4;display:inline-block;animation:blink 1.2s infinite}
.typing i:nth-child(2){animation-delay:.2s}
.typing i:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.3;transform:scale(.8)}40%{opacity:1;transform:scale(1)}}
.input-area{background:white;border-radius:16px;border:1px solid #E2EAF4;padding:14px 16px;margin-top:12px;box-shadow:0 2px 12px rgba(12,68,124,0.06)}
.inp-row{display:flex;gap:10px;align-items:center;margin-bottom:10px}
#inp{flex:1;border:1.5px solid #B5D4F4;border-radius:24px;padding:10px 18px;font-size:14px;outline:none;transition:all .2s;font-family:inherit;background:white;color:#1a1a2e}
#inp:focus{border-color:#185FA5;box-shadow:0 0 0 3px rgba(55,138,221,0.12)}
#inp::placeholder{color:#aab8cc}
.btn-send{background:#0C447C;color:white;border:none;border-radius:24px;padding:10px 22px;font-size:13px;cursor:pointer;font-weight:500;transition:.2s;white-space:nowrap;box-shadow:0 2px 8px rgba(12,68,124,0.25)}
.btn-send:hover{background:#185FA5}
.btn-send:disabled{background:#a0b4c8;cursor:not-allowed}
.btn-clear{background:white;color:#778899;border:1.5px solid #dde4ee;border-radius:24px;padding:10px 16px;font-size:13px;cursor:pointer;transition:.2s;white-space:nowrap}
.btn-clear:hover{background:#F5F8FC;color:#185FA5}
.voice-bar{display:flex;align-items:center;gap:10px;padding-top:8px;border-top:1px solid #F0F4F8}
.mic-btn{width:34px;height:34px;border-radius:50%;border:1.5px solid #B5D4F4;background:white;display:flex;align-items:center;justify-content:center;cursor:pointer;font-size:16px;transition:.2s;flex-shrink:0}
.mic-btn:hover{background:#E6F1FB;border-color:#378ADD}
.mic-btn.recording{background:#C00000 !important;border-color:#C00000 !important;animation:pulse .8s infinite}
@keyframes pulse{0%,100%{box-shadow:0 0 0 0 rgba(192,0,0,0.35)}50%{box-shadow:0 0 0 8px rgba(192,0,0,0)}}
.voice-status{font-size:12px;color:#8899BB;flex:1}
.voice-status.active{color:#C00000;font-weight:500}
.tts-btn{font-size:12px;color:#185FA5;border:1px solid #B5D4F4;border-radius:18px;padding:5px 14px;background:white;cursor:pointer;white-space:nowrap;transition:.15s}
.tts-btn:hover{background:#E6F1FB}
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div class="hdr-icon">🏨</div>
    <div>
      <div class="hdr-name">华住 AI 智能助手</div>
      <div class="hdr-sub">全季 · 汉庭 · 桔子 · 漫心 &nbsp;|&nbsp; 智能问答 · 实时查询 · RAG知识库</div>
    </div>
    <div class="hdr-badge"><div class="dot"></div>系统在线</div>
  </div>
  <div class="quick">
    <div class="q-label">💬 快捷问题（点击填入输入框）</div>
    <div class="q-btns">
      <span class="qb">全季几点入住？</span>
      <span class="qb">查上海全季房价，要高楼层</span>
      <span class="qb">上海天气怎么样</span>
      <span class="qb">酒店附近有地铁吗</span>
      <span class="qb">会员积分怎么用</span>
      <span class="qb">有没有早餐</span>
      <span class="qb">能带宠物入住吗</span>
      <span class="qb">退订政策是什么</span>
    </div>
  </div>
  <div class="msgs" id="msgs">
    <div class="welcome" id="welcome">
      <div class="w-icon">🏨</div>
      <div class="w-title">欢迎使用华住AI智能助手</div>
      <div class="w-sub">我可以帮您查询房价、天气、周边交通<br>以及解答入住政策、会员积分等问题</div>
    </div>
  </div>
  <div class="input-area">
    <div class="inp-row">
      <input id="inp" type="text" placeholder="请输入您的问题，如：帮我查上海全季的房价...">
      <button class="btn-send" id="btn-send">发送</button>
      <button class="btn-clear" id="btn-clear">清空</button>
    </div>
    <div class="voice-bar">
      <button class="mic-btn" id="mic-btn" title="点击开始语音输入">🎤</button>
      <span class="voice-status" id="voice-status">点击麦克风开始语音输入（需Chrome浏览器）</span>
      <button class="tts-btn" id="tts-btn">🔊 朗读回复</button>
    </div>
  </div>
</div>
<script>
var lastReply = '';
var isRecording = false;
var recognition = null;
function md(text){return text.replace(/\*\*(.+?)\*\*/g,'<strong>$1</strong>').replace(/\n/g,'<br>');}
function addMsg(role,text){
  var w=document.getElementById('welcome');if(w)w.remove();
  var msgs=document.getElementById('msgs');
  var row=document.createElement('div');row.className='row '+role;
  var av=document.createElement('div');av.className='av av-'+role;av.textContent=role==='user'?'我':'AI';
  var bbl=document.createElement('div');bbl.className='bbl '+role;bbl.innerHTML=md(text);
  row.appendChild(av);row.appendChild(bbl);msgs.appendChild(row);msgs.scrollTop=msgs.scrollHeight;
}
function addTyping(){
  var w=document.getElementById('welcome');if(w)w.remove();
  var msgs=document.getElementById('msgs');
  var row=document.createElement('div');row.className='row bot';row.id='typing';
  row.innerHTML='<div class="av av-bot">AI</div><div class="bbl bot"><div class="typing"><i></i><i></i><i></i></div></div>';
  msgs.appendChild(row);msgs.scrollTop=msgs.scrollHeight;
}
function removeTyping(){var t=document.getElementById('typing');if(t)t.remove();}
function autoSpeak(text){lastReply=text;}
function sendMsg(text){
  text=(text||document.getElementById('inp').value).trim();
  if(!text)return;
  document.getElementById('inp').value='';
  document.getElementById('btn-send').disabled=true;
  addMsg('user',text);addTyping();
  fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text})})
  .then(function(r){return r.json();})
  .then(function(data){
    removeTyping();
    var reply=data.reply||'抱歉，处理失败，请重试。';
    addMsg('bot',reply);autoSpeak(reply);
    document.getElementById('btn-send').disabled=false;
    document.getElementById('inp').focus();
  })
  .catch(function(e){removeTyping();addMsg('bot','网络错误，请稍后重试。');document.getElementById('btn-send').disabled=false;});
}
document.addEventListener('DOMContentLoaded',function(){
  document.querySelectorAll('.qb').forEach(function(btn){
    btn.addEventListener('click',function(){document.getElementById('inp').value=btn.textContent;document.getElementById('inp').focus();});
  });
  document.getElementById('btn-send').addEventListener('click',function(){sendMsg();});
  document.getElementById('inp').addEventListener('keydown',function(e){if(e.key==='Enter'&&!e.shiftKey){e.preventDefault();sendMsg();}});
  document.getElementById('btn-clear').addEventListener('click',function(){
    document.getElementById('msgs').innerHTML='<div class="welcome" id="welcome"><div class="w-icon">🏨</div><div class="w-title">欢迎使用华住AI智能助手</div><div class="w-sub">我可以帮您查询房价、天气、周边交通<br>以及解答入住政策、会员积分等问题</div></div>';
    lastReply='';fetch('/clear',{method:'POST'});
  });
  if('webkitSpeechRecognition' in window||'SpeechRecognition' in window){
    var SR=window.SpeechRecognition||window.webkitSpeechRecognition;
    recognition=new SR();recognition.lang='zh-CN';recognition.continuous=false;recognition.interimResults=true;
    recognition.onstart=function(){isRecording=true;document.getElementById('mic-btn').classList.add('recording');document.getElementById('mic-btn').textContent='⏹';document.getElementById('voice-status').textContent='🔴 正在录音，请说话...';document.getElementById('voice-status').className='voice-status active';};
    recognition.onresult=function(e){var t='';for(var i=e.resultIndex;i<e.results.length;i++)t+=e.results[i][0].transcript;document.getElementById('inp').value=t;document.getElementById('voice-status').textContent=e.results[e.results.length-1].isFinal?('✅ 识别完成：'+t):('识别中：'+t);};
    recognition.onend=function(){isRecording=false;document.getElementById('mic-btn').classList.remove('recording');document.getElementById('mic-btn').textContent='🎤';document.getElementById('voice-status').className='voice-status';var t=document.getElementById('inp').value.trim();document.getElementById('voice-status').textContent=t?'识别完成，已填入输入框，按回车或点发送提交':'未识别到语音，请重试';};
    recognition.onerror=function(e){isRecording=false;document.getElementById('mic-btn').classList.remove('recording');document.getElementById('mic-btn').textContent='🎤';document.getElementById('voice-status').className='voice-status';document.getElementById('voice-status').textContent='语音识别失败：'+e.error;};
    document.getElementById('mic-btn').addEventListener('click',function(){if(isRecording){recognition.stop();}else{document.getElementById('inp').value='';recognition.start();}});
  }else{document.getElementById('voice-status').textContent='请使用Chrome浏览器以支持语音识别';document.getElementById('mic-btn').style.opacity='0.4';document.getElementById('mic-btn').style.cursor='not-allowed';}
  document.getElementById('tts-btn').addEventListener('click',function(){
    if(!lastReply){alert('请先发送一条消息再使用朗读功能');return;}
    if(!('speechSynthesis' in window)){alert('当前浏览器不支持语音播报');return;}
    window.speechSynthesis.cancel();
    var clean=lastReply.replace(/\*\*/g,'').replace(/\n/g,'。').replace(/[🌤🏨📍📚💡⭐🏷👇]/g,'');
    var utter=new SpeechSynthesisUtterance(clean);utter.lang='zh-CN';utter.rate=1.0;
    var voices=window.speechSynthesis.getVoices();
    for(var i=0;i<voices.length;i++){if(voices[i].lang.indexOf('zh')!==-1){utter.voice=voices[i];break;}}
    window.speechSynthesis.speak(utter);
  });
});
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.json
        user_message = (data.get("message") or "").strip()
        if not user_message:
            return jsonify({"reply": "请输入问题"})
        sid = request.remote_addr
        if sid not in sessions:
            sessions[sid] = create_chat_manager()
        state = sessions[sid]
        try: state.add_user_message(user_message)
        except: pass
        tool_results = {}
        try:
            intents, tools_to_call = detect_intent(user_message)
            for tool_name in tools_to_call:
                try:
                    params = extract_params_from_message(user_message, tool_name)
                    result = call_tool(tool_name, **params)
                    tool_results[tool_name] = result
                except: pass
        except: pass
        rag_context = ""
        try:
            rag = get_rag()
            if rag:
                rag_results = rag.retrieve(user_message, top_k=3)
                rag_context = rag.format_context(rag_results)
        except: pass
        try: reply = generate_reply(user_message, tool_results, rag_context)
        except: reply = "抱歉，处理时遇到错误，请重试。"
        try: state.add_assistant_message(reply)
        except: pass
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"reply": "系统错误，请刷新页面重试。"})

@app.route("/clear", methods=["POST"])
def clear():
    sid = request.remote_addr
    if sid in sessions: sessions[sid].clear()
    return jsonify({"ok": True})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    app.run(host="0.0.0.0", port=port, debug=False)
    