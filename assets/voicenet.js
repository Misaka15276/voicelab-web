function voiceMel(audio16,filters){
  const samples=new Float32Array(480400),count=Math.min(480000,audio16.length);
  samples.set(audio16.subarray(0,count),200);
  for(let i=1;i<=200;i++){
    samples[200-i]=samples[200+i];
    samples[480199+i]=samples[480199-i];
  }
  const cos=new Float64Array(1600),sin=new Float64Array(1600);
  for(let i=0;i<1600;i++){
    const angle=-2*Math.PI*i/400;
    cos[i]=Math.cos(angle);
    sin[i]=Math.sin(angle);
  }
  const order=new Uint16Array(400),window=new Float64Array(400);
  for(let i=0;i<400;i++){
    const group=i>>4,r=((i&1)<<3)|((i&2)<<1)|((i&4)>>1)|((i&8)>>3);
    order[i]=Math.floor(group/5)+5*(group%5)+25*r;
    window[i]=.5-.5*cos[order[i]];
  }
  const first=new Uint16Array(80),last=new Uint16Array(80);
  for(let m=0;m<80;m++){
    let a=0,b=201;
    while(a<b&&filters[201*m+a]===0)a++;
    while(b>a&&filters[201*m+b-1]===0)b--;
    first[m]=a;
    last[m]=b;
  }
  const re=new Float64Array(400),im=new Float64Array(400);
  const xr=new Float64Array(400),xi=new Float64Array(400),power=new Float64Array(201);
  const out=new Float32Array(3000*80);
  out.fill(-10);
  let max=-10;
  for(let t=0;t<3000&&160*t<count+200;t++){
    const offset=t*160;
    for(let i=0;i<400;i++)re[i]=samples[offset+order[i]]*window[i];
    im.fill(0);
    for(let size=2;size<=16;size*=2){
      const half=size/2,step=400/size;
      for(let base=0;base<400;base+=size){
        for(let i=base,k=0;i<base+half;i++,k+=step){
          const j=i+half;
          const a=re[j]*cos[k]-im[j]*sin[k],b=re[j]*sin[k]+im[j]*cos[k];
          re[j]=re[i]-a;
          im[j]=im[i]-b;
          re[i]+=a;
          im[i]+=b;
        }
      }
    }
    for(let base=0;base<400;base+=80){
      for(let k=0;k<80;k++){
        let j=base+(k&15),a=re[j],b=im[j];
        const step=5*k;
        for(let q=1;q<5;q++){
          j+=16;
          const z=q*step;
          a+=re[j]*cos[z]-im[j]*sin[z];
          b+=re[j]*sin[z]+im[j]*cos[z];
        }
        xr[base+k]=a;
        xi[base+k]=b;
      }
    }
    for(let k=0;k<=200;k++){
      let j=k%80,a=xr[j],b=xi[j];
      for(let q=1;q<5;q++){
        j+=80;
        const z=q*k;
        a+=xr[j]*cos[z]-xi[j]*sin[z];
        b+=xr[j]*sin[z]+xi[j]*cos[z];
      }
      power[k]=a*a+b*b;
    }
    for(let m=0;m<80;m++){
      let energy=0;
      for(let k=first[m];k<last[m];k++)energy+=power[k]*filters[m*201+k];
      const v=Math.log10(Math.max(1e-10,energy));
      out[t*80+m]=v;
      if(v>max)max=v;
    }
  }
  for(let i=0;i<out.length;i++)out[i]=(Math.max(max-8,out[i])+4)*.25;
  return out;
}

function voiceGpu(){
  const lut=new Float32Array(65536);
  for(let n=0;n<65536;n++){
    const e=(n>>10)&31, f=n&1023;
    lut[n]=(n&32768?-1:1)*(e?(1+f/1024)*2**(e-15):f*2**-24);
  }
  async function loadWeights(){
    const manifest=await fetch("../models/catalog.json",{cache:"force-cache"});
    if(!manifest.ok)throw Error("VoiceNet manifest");
    const {chunks}=await manifest.json();
    const total=chunks.reduce((s,v)=>s+v.size,0);
    let done=0,next=0,last=-1;
    function progress(n){
      done+=n;
      const percent=Math.floor(100*done/total);
      if(percent!==last){last=percent;postMessage({progress:percent})}
    }
    async function read(){
      while(next<chunks.length){
        const chunk=chunks[next++];
        const res=await fetch("../models/"+chunk.file,{cache:"force-cache"});
        if(!res.ok)throw Error("VoiceNet download");
        let bytes;
        if(res.body?.getReader){
          const reader=res.body.getReader();
          bytes=new Uint8Array(chunk.size);
          let cursor=0;
          for(;;){
            const step=await reader.read();
            if(step.done)break;
            bytes.set(step.value,cursor);
            cursor+=step.value.length;
            progress(step.value.length);
          }
          if(cursor!==chunk.size)throw Error("Incomplete weights");
        }else{
          bytes=new Uint8Array(await res.arrayBuffer());
          if(bytes.length!==chunk.size)throw Error("Incomplete weights");
          progress(bytes.length);
        }
        for(const [key,offset,count,stride] of chunk.entries){
          let data;
          if(stride===2){
            const raw=new Uint16Array(bytes.buffer,offset,count);
            data=new Float32Array(count);
            for(let i=0;i<count;i++)data[i]=lut[raw[i]];
          }else data=new Float32Array(bytes.buffer,offset,count);
          if(/^(blocks[.]|conv|positional|ln_post)/.test(key))gpu[key]=buffer(count,data);
          else cpu[key]=data.slice();
        }
      }
    }
    await Promise.all([read(),read(),read()]);
  }
  let device,encoder;
  const gpu={},cpu={},pipelines=new Map();
  function buffer(n,data){
    const b=device.createBuffer({size:n*4,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC});
    if(data)device.queue.writeBuffer(b,0,data);
    return b;
  }
  async function setup(){
    const adapter=await navigator.gpu.requestAdapter({powerPreference:"high-performance"});
    if(!adapter)throw Error("WebGPU");
    device=await adapter.requestDevice();
    device.lost.then(()=>postMessage({failed:true}));
    device.pushErrorScope("out-of-memory");
    await loadWeights();
    const n=1500*768;
    for(const name of ["state","tmp","norm","q","k","v","ctx"])gpu[name]=buffer(n);
    gpu.zero=buffer(768);
    gpu.wide=buffer(4*n);
    gpu.scores=buffer(12*1500*1500);
    gpu.mel=buffer(3000*80);
    if(await device.popErrorScope())throw Error("GPU memory");
  }
  function run(buffers,src,x,y=1,z=1){
    let pipe=pipelines.get(src);
    if(!pipe){
      const decl=buffers.map((_,i)=>'@group(0) @binding('+i+') var<storage,'+(i===buffers.length-1?'read_write':'read')+'> b'+i+': array<vec4f>;').join('\n');
      pipe=device.createComputePipeline({layout:"auto",compute:{module:device.createShaderModule({code:decl+'\n'+src}),entryPoint:"main"}});
      pipelines.set(src,pipe);
    }
    const entries=buffers.map((buffer,binding)=>({binding,resource:{buffer}}));
    const group=device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries});
    const pass=encoder.beginComputePass();
    pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.dispatchWorkgroups(x,y,z);pass.end();
  }
  function linear(input,name,out,dim,width,skip=null,stride=0,gelu=false){
    const args=[input,gpu[name+".weight"],gpu[name+".bias"]||gpu.zero];
    if(skip)args.push(skip);
    const dest="b"+args.length;
    args.push(out);
    const d=dim/4,w=width/4,rows=stride===1?3000:1500;
    const read=stride?`
      let pos=r*${stride}u+k/${d}u;
      if(pos==0u || pos>${stride*rows}u){return vec4f(0.0);}
      return b0[(pos-1u)*${d}u+k%${d}u];`:`return b0[r*${d}u+k];`;
    const four=fn=>[0,1,2,3].map(fn).join('\n');
    run(args,`
      fn take(r:u32,k:u32)->vec4f{${read}}
      @compute @workgroup_size(8,8)
      fn main(@builtin(global_invocation_id) id:vec3u){
        let col=id.x;
        let row=id.y*4u;
        if(row>=${rows}u||col>=${w}u){return;}
        ${four(i=>`var v${i}=b2[col];`)}
        for(var k=0u;k<${d*(stride?3:1)}u;k++){
          ${four(i=>`let w${i}=b1[(k*4u+${i}u)*${w}u+col];`)}
          ${four(i=>`let s${i}=take(row+${i}u,k);
            v${i}+=s${i}.x*w0+s${i}.y*w1+s${i}.z*w2+s${i}.w*w3;`)}
        }
        ${four(i=>`let j${i}=(row+${i}u)*${w}u+col;
          ${gelu?`v${i}=v${i}*0.5*(vec4f(1.0)+tanh(0.79788456*(v${i}+0.044715*v${i}*v${i}*v${i})));`:""}
          ${dest}[j${i}]=v${i}${skip?`+b3[j${i}]`:""};`)}
      }`,Math.ceil(w/8),Math.ceil(rows/32));
  }
  function normalize(x,ln,out,pool=false){
    run([x,gpu[ln+".weight"],gpu[ln+".bias"],out],`
      var<workgroup> sums:array<vec2f,256>;
      @compute @workgroup_size(256)
      fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32){
        let j=group.x*192u+i;
        var a=vec4f(0.0);
        if(i<192u){a=${pool?"(b0[j+group.x*192u]+b0[j+group.x*192u+192u])*0.5":"b0[j]"};}
        sums[i]=vec2f(dot(a,vec4f(1.0)),dot(a,a));
        workgroupBarrier();
        for(var t=128u;t>0u;t=t>>1u){
          if(i<t){sums[i]+=sums[i+t];}
          workgroupBarrier();
        }
        if(i<192u){
          let stats=sums[0]/768.0;
          let inv=inverseSqrt(max(0.0,stats.y-stats.x*stats.x)+0.00001);
          b3[j]=(a-vec4f(stats.x))*inv*b1[i]+b2[i];
        }
      }`,pool?750:1500);
  }
  function attention(){
    run([gpu.q,gpu.k,gpu.scores],`
      @compute @workgroup_size(8,8)
      fn main(@builtin(global_invocation_id) id:vec3u){
        if(id.x>=375u||id.y>=1500u){return;}
        let a=id.y*192u+id.z*16u;
        let b=id.x*768u+id.z*16u;
        var v=vec4f(0.0);
        for(var k=0u;k<16u;k++){
          let q=b0[a+k];
          v+=vec4f(dot(q,b1[b+k]),dot(q,b1[b+k+192u]),dot(q,b1[b+k+384u]),dot(q,b1[b+k+576u]));
        }
        b2[(id.z*1500u+id.y)*375u+id.x]=v*0.125;
      }`,47,188,12);
    run([gpu.scores],`
      var<workgroup> work:array<f32,256>;
      @compute @workgroup_size(256)
      fn main(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32){
        let j=group.x*375u+i;
        let a=b0[j];
        var b=vec4f(-1e30);
        if(i<119u){b=b0[j+256u];}
        let q=max(a,b);
        work[i]=max(max(q.x,q.y),max(q.z,q.w));
        workgroupBarrier();
        for(var s=128u;s>0u;s=s>>1u){
          if(i<s){work[i]=max(work[i],work[i+s]);}
          workgroupBarrier();
        }
        let peak=vec4f(work[0]);
        workgroupBarrier();
        let e=exp(a-peak);
        let f=exp(b-peak);
        work[i]=dot(e+f,vec4f(1.0));
        workgroupBarrier();
        for(var s=128u;s>0u;s=s>>1u){
          if(i<s){work[i]+=work[i+s];}
          workgroupBarrier();
        }
        b0[j]=e/work[0];
        if(i<119u){b0[j+256u]=f/work[0];}
      }`,18000);
    run([gpu.scores,gpu.v,gpu.ctx],`
      @compute @workgroup_size(16,8)
      fn main(@builtin(global_invocation_id) id:vec3u){
        if(id.y>=1500u){return;}
        let j=(id.z*1500u+id.y)*375u;
        let col=id.z*16u+id.x;
        var v=vec4f(0.0);
        for(var k=0u;k<375u;k++){
          let a=b0[j+k];
          let t=k*768u+col;
          v+=a.x*b1[t]+a.y*b1[t+192u]+a.z*b1[t+384u]+a.w*b1[t+576u];
        }
        b2[id.y*192u+col]=v;
      }`,1,188,12);
  }
  function dense(x,w,b,activation=false){
    const y=b.slice();
    for(let r=0;r<b.length;r++){
      let sum=b[r];
      for(let c=0;c<x.length;c++)sum+=w[r*x.length+c]*x[c];
      y[r]=activation?sum*.5*(1+Math.tanh(.79788456*(sum+.044715*sum*sum*sum))):sum;
    }
    return y;
  }
  async function encode(audio){
    const g=gpu,mel=voiceMel(audio,cpu.mel_filters);
    device.queue.writeBuffer(g.mel,0,mel);
    device.pushErrorScope("validation");
    encoder=device.createCommandEncoder();
    linear(g.mel,"conv1",g.wide,80,768,null,1,true);
    linear(g.wide,"conv2",g.state,768,768,g.positional_embedding,2,true);
    for(let i=0;i<12;i++){
      postMessage({layer:i+1});
      const p="blocks."+i+".";
      normalize(g.state,p+"attn_ln",g.norm);
      for(const [name,out] of [["query",g.q],["key",g.k],["value",g.v]])linear(g.norm,p+"attn."+name,out,768,768);
      attention();
      linear(g.ctx,p+"attn.out",g.tmp,768,768,g.state);
      normalize(g.tmp,p+"mlp_ln",g.norm);
      linear(g.norm,p+"mlp.0",g.wide,768,3072,null,0,true);
      linear(g.wide,p+"mlp.2",g.state,3072,768,g.tmp);
      device.queue.submit([encoder.finish()]);
      const err=await device.popErrorScope();
      if(err)throw Error(err.message);
      await device.queue.onSubmittedWorkDone();
      device.pushErrorScope("validation");
      encoder=device.createCommandEncoder();
    }
    normalize(g.state,"ln_post",g.norm,true);
    const size=750*768*4;
    const read=device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    encoder.copyBufferToBuffer(g.norm,0,read,0,size);
    device.queue.submit([encoder.finish()]);
    const err=await device.popErrorScope();
    if(err)throw Error(err.message);
    await read.mapAsync(GPUMapMode.READ);
    const y=new Float32Array(read.getMappedRange());
    let x=new Float32Array(768);
    for(let j=0;j<y.length;j++)x[j%768]+=y[j]/750;
    read.unmap();read.destroy();
    for(const name of ["proj","audio_proj.0","audio_proj.2"])x=dense(x,cpu[name+".weight"],cpu[name+".bias"],name==="audio_proj.0");
    const n=Math.hypot(...x);
    if(!Number.isFinite(n)||n<1e-8)throw Error("VoiceCLAP");
    return x.map(v=>v/n);
  }
  function predict(x,name){
    const input=x.map((v,j)=>(v-cpu[name+".mu"][j])/Math.max(cpu[name+".sd"][j],1e-8));
    const h=dense(input,cpu[name+".w1"],cpu[name+".b1"],true);
    const value=dense(h,cpu[name+".w2"],cpu[name+".b2"])[0];
    if(!Number.isFinite(value))throw Error(name);
    return Math.min(6,Math.max(0,value));
  }
  let ready=false;
  onmessage=async({data})=>{
    try{
      if(!ready){await setup();ready=true}
      const x=await encode(data.subarray(0,480000));
      if(data.length>480000){
        const other=await encode(data.subarray(480000));
        for(let j=0;j<x.length;j++)x[j]+=other[j];
        const n=Math.hypot(...x);
        for(let j=0;j<x.length;j++)x[j]/=n;
      }
      const result={gender:predict(x,"GEND"),maturity:predict(x,"AGEV"),brightness:predict(x,"BRGT")};
      if(cpu["ROUG.mu"])Object.assign(result,{fullness:predict(x,"FULL"),harmonicity:predict(x,"HARM"),
        roughness:predict(x,"ROUG"),head:predict(x,"R_HEAD"),chest:predict(x,"R_CHST")});
      postMessage(result);
    }catch(e){postMessage({failed:true,error:String(e)})}
  };
}
voiceGpu();
