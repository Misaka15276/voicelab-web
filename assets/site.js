(()=>{
  const work=$("workbench"),button=$("begin"),prompt=$("prompt");
  const tools=$("moreTools"),manual=$("recordTools");
  tools.appendChild(manual);
  manual.hidden=false;
  tools.ontoggle=()=>{if(tools.open)drawWave()};
  function positionResults(){
    if(work.hidden)return;
    const bottom=$("intro").getBoundingClientRect().bottom;
    work.style.marginTop=Math.min(0,$("pick").getBoundingClientRect().bottom-bottom+18)+"px";
  }
  window.addEventListener("resize",positionResults);
  button.onclick=record;
  $("pick").onclick=()=>$("file").click();
  document.querySelector(".logo").onclick=e=>{e.preventDefault();window.scrollTo(0,0)};
  function syncHome(){
    const recording=mode==="record",waiting=mode==="request",reading=mode==="load";
    const previous=samples.some(Boolean);
    button.disabled=waiting||reading;
    $("pick").disabled=locked();
    button.classList.toggle("capturing",recording);
    button.querySelector("use").setAttribute("href",recording?"#square":"#microphone");
    button.querySelector("b").textContent=recording?"停止录音":waiting?"等待授权":reading?"正在导入":current()?"重新录音":"开始录音";
    if(recording){
      if(!$("liveTime"))prompt.innerHTML='录音中　<span id="liveTime">00:00</span>';
    }else{
      prompt.textContent=waiting?"请允许浏览器使用麦克风":reading?"正在读取音频…":
        !$("notice").hidden?$("notice").textContent:
        current()?.pending?"轻量 AI · Bi-LSTM 分析中…":
        current()?.upgrading?(deepStatus||"正在准备完整版 VoiceNet…"):
        !current()?"用平时的声音说 5–10 秒":
        !current().result?.usable?"请查看下方录音提示":
        Number.isFinite(current().result.ai?.maturity)?"分析完成 · 完整版 VoiceNet":
        current().result.ai?"分析完成 · 轻量 AI（Bi-LSTM）":"分析完成 · 仅声学规则";
    }
    work.hidden=!previous;
    positionResults();
  }
  let wasBusy=false,noticeTimer;
  function notifyUpgrade(message){
    const el=$("upgrade-notice");
    clearTimeout(noticeTimer);
    el.textContent=message;
    el.hidden=false;
    noticeTimer=setTimeout(()=>el.hidden=true,3500);
  }
  window.refreshBoost=()=>{
    const items=samples.filter(s=>s?.result?.usable&&s.audio16);
    syncHome();
    const busy=items.some(s=>s.upgrading);
    const ok=items.length>0&&items.every(s=>Number.isFinite(s.result.ai?.maturity));
    const progress=$("upgrade-progress");
    $("boost").hidden=!current()||!items.length||locked();
    $("boost").dataset.state=busy?"busy":ok?"done":deepFailed?"failed":"idle";
    $("upgrade").hidden=ok||!navigator.gpu;
    $("upgrade").disabled=busy;
    $("upgrade").textContent=busy?"切换中…":deepFailed?"重试增强":"增强分析";
    progress.hidden=!busy;
    if(deepProgress==null)progress.removeAttribute("value");
    else progress.value=deepProgress;
    const method=current()?.result?.ai?"轻量 AI":"声学规则";
    $("upgrade-text").textContent=busy?(deepStatus||"正在切换到增强版 VoiceNet…"):
      ok?"已启用增强版 VoiceNet，音色结果已更新。":
      deepFailed?deepError+"已保留原有结果。":
      !navigator.gpu?"当前浏览器不支持 WebGPU，本次使用"+method+"分析。":
      "可用完整版 VoiceNet 分析质感和共鸣。首次约 177 MiB，建议连接 Wi-Fi。";
    if(wasBusy&&!busy&&!locked()&&items.length){
      if(ok)notifyUpgrade("已切换到增强版 VoiceNet，结果已更新");
      else if(deepFailed)notifyUpgrade(deepError);
    }
    wasBusy=busy;
  };
  $("upgrade").onclick=()=>{
    if(locked()||enhanced)return;
    deepFailed=false;
    enhanced=true;
    notifyUpgrade("正在切换到增强版，完成后自动更新结果");
    for(const item of samples){
      if(!item?.audio16||!item.result?.usable||Number.isFinite(item.result.ai?.maturity))continue;
      item.upgrading=true;
      queue=queue.then(()=>updateNet(item,item.audio16));
    }
    showResults();
  };
  syncHome();
})();
