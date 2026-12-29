// Inline depth selector. The original integer remains the serialized workflow input.
import { app } from "../../scripts/app.js";

app.registerExtension({
  name:"Refrain.Depth",
  // Normalize earlier saved widget labels before LiteGraph assigns combo values.
  beforeConfigureGraph(graph) {
    for (const node of graph?.nodes ?? []) {
      if (node.type !== "RefrainStudio") continue;
      const named = node.widgets_values_named;
      const values = node.widgets_values;
      const saved = named?.checkpoint ?? values?.[0];
      if (typeof saved !== "string") continue;
      let next = saved;
      if (saved !== "BF16" && saved !== "FP8") {
        next = saved.endsWith(" • FP8") ? "FP8" : "BF16";
        if (!saved.endsWith(" • Original") && !saved.endsWith(" • FP8")) {
          app.extensionManager?.toast?.add?.({
            severity:"warn", summary:"Refrain",
            detail:"This workflow used an unavailable checkpoint. Review the BF16 selection before running.",
            life:7000
          });
        }
      }
      // ComfyUI restores named widgets first. Keep positional saves in sync.
      const memory = named?.memory || values?.[3] || "Standard";
      if (named) { named.checkpoint = next; named.memory = memory; }
      if (Array.isArray(values)) { values[0] = next; values[3] = memory; }
    }
  },
  beforeRegisterNodeDef(type,def) {
    if(def.name!=="RefrainStudio")return;
    const proto=type.prototype;
    const start=proto.onNodeCreated, configure=proto.onConfigure;
    proto.onNodeCreated=function(...args){
      const res=start?.apply(this,args);
      const widget=this.widgets?.find(w=>w.name==="loops");
      if(!widget)return res;
      const host=document.createElement("div");
      const root=host.attachShadow({mode:"open"});
      root.innerHTML=`<style>
        :host{display:block;height:100%;box-sizing:border-box;padding:0 6px}
        div{background:#16171b;display:grid;grid-template-columns:repeat(3,1fr);border:1px solid #353941;gap:4px;
        border-radius:9px;padding:4px;height:51px;box-sizing:border-box}
        button{min-width:0;cursor:pointer;color:#bbbdc6;background:transparent;border-radius:6px;
        font:600 12px/1.25 Inter,system-ui,sans-serif;white-space:nowrap;border:1px solid transparent}
        button:hover{background:#2c3037}button[aria-pressed=true]{border-color:#54b8a199;background:#1a3835;color:#c9fff3}
        span{font-size:11px;display:block;font-weight:450;opacity:.8}
        button:focus-visible{outline:2px solid #8be6d0}
              output{display:block;font:500 11.5px/20px Inter,system-ui,sans-serif;color:#aebec3;text-align:center}
        output[data-live="true"]{color:#94dfca}
      </style><div role="group" aria-label="Loop passes"></div><output aria-live="polite"></output>`;
      const row=root.querySelector("div");
      const buttons=[1,2,3].map(n=>{
        const btn=document.createElement("button");
        btn.type="button";btn.innerHTML=n+(n===1?" pass":" passes")+"<span>"+(16+12*n)+" calls</span>";
        btn.title="Run "+n+" pass"+(n===1?"":"es")+" through the 12 shared blocks";
        btn.addEventListener("click",e=>{
          e.stopPropagation();
          if(+widget.value===n)return;
          app.graph?.beforeChange?.();
          widget.value=n;
          widget.callback?.(n);
          this.refrainSyncDepth();
          this.setDirtyCanvas(true,true);
          app.graph?.afterChange?.();
        });
        row.appendChild(btn);
        return btn;
      });
      const info=root.querySelector("output");
      const file=this.widgets.find(w=>w.name==="checkpoint");
      const engine=this.widgets.find(w=>w.name==="engine");
      const memory=this.widgets.find(w=>w.name==="memory");
      const sync=()=>{
        const packed=file.value==="FP8";
        buttons.forEach((b,i)=>{
          b.setAttribute("aria-pressed",String(+widget.value===i+1));
        });
        let text;
        if(engine.value==="Eager") text=packed ? "FP8 decoded · BF16" : "BF16 · Eager";
        else if(engine.value.startsWith?.("Native")) text=packed ? "W8A8 · FP8 weights" : "W8A8 · quantize at load";
        else if(packed) text="FP8 if supported · BF16 fallback";
        else text="BF16 · " + engine.value;
        if(memory && memory.value!=="Standard") {
          if(engine.value==="Native FP8") text=(packed?"W8A8":"W8A8 at load")+" · "+memory.value;
          else if(engine.value==="Auto" && packed) text=memory.value+" if Native FP8 is available";
          else text="Memory preset inactive · use Native FP8";
        }
        const seen=this.refrainActual;
        const isCurrent=seen && [file.value, String(widget.value),engine.value,memory?.value].every((v,i)=>v===seen.refrain_selection?.[i]);
        info.dataset.live=String(!!isCurrent);
        info.textContent=isCurrent ? "Loaded · "+seen.refrain_precision[0] : text;
        info.title=info.textContent;
      };
      for (const option of [file,engine,memory].filter(Boolean)){
        const saved=option.callback;
        option.callback=function(...args){
          const value=saved?.apply(this,args);
          sync();
          return value;
        };
      }
      this.refrainSyncDepth=sync;
      const cb=widget.callback;
      widget.callback=function(...args){const value=cb?.apply(this,args);sync();return value};
      widget.hidden=true;
      widget.options={...(widget.options||{}),hidden:true};
      widget.computeSize=()=>[0,-4];
      widget.computeLayoutSize=()=>({minHeight:0,maxHeight:0,minWidth:0});
      widget.draw=widget.drawWidget=()=>{};
      for(const ev of ["pointerdown","mousedown","keydown","wheel"])host.addEventListener(ev,e=>e.stopPropagation());
      const display=this.addDOMWidget("refrain_depth","REFRAIN_DEPTH",host,{serialize:false,hideOnZoom:false});
      display.computeSize=w=>[w,75];
      display.computeLayoutSize=()=>({minHeight:75,maxHeight:75,minWidth:245});
      this.setSize([Math.max(this.size[0],310),Math.max(this.size[1],224)]);
      setTimeout(sync,0);
      return res;
    };
    const onExecuted=proto.onExecuted;
    proto.onExecuted=function(message,...args){
      const result=onExecuted?.call(this,message,...args);
      this.refrainActual=message?.refrain_precision ? message : null;
      this.refrainSyncDepth?.();
      return result;
    };
    proto.onConfigure=function(...args){const v=configure?.apply(this,args);this.refrainSyncDepth?.();return v};
  },
});
