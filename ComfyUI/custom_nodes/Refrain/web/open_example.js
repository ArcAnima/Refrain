// Only explicit links open a template. No automatic saves, uploads or prompt submission.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
const params = new URL(location.href).searchParams;
const pick = params.get("refrain")?.toLowerCase();
const memoryProfile = new Map([["balanced","Balanced"],["minimum","Minimum VRAM"]]).get(pick);
const primary = (pick === "studio" || memoryProfile) ? "Studio" :
  ["compare","engines"].includes(pick) ? "Compare" : null;

function fit() {
  const nodes=app.graph._nodes;
  if (!nodes.length) return;
  const x=Math.min(...nodes.map(n=>n.pos[0]))-40;
  const y=Math.min(...nodes.map(n=>n.pos[1]))-122;
  const w=Math.max(...nodes.map(n=>n.pos[0]+n.size[0]))-x+40;
  const h=Math.max(...nodes.map(n=>n.pos[1]+n.size[1]))-y+45;
  const {width,height}=app.canvas.canvas.getBoundingClientRect();
  const scale=Math.max(.22,Math.min(1,(width-96)/w,(height-104)/h));
  const ds=app.canvas.ds;
  if (!ds || !Number.isFinite(scale)) return;
  ds.scale=scale;
  ds.offset[0]=(width/scale-w)/2-x;
  ds.offset[1]=(height/scale-h)/2-y+14/scale;
  app.canvas.setDirty(true,true);
}

if (primary) app.registerExtension({
  name: "Refrain.OpenExample",
  setup() {
    async function open() {
      for(let attempt=0;attempt<180;attempt++) {
        if (app.graph && app.canvas && window.LiteGraph?.registered_node_types?.RefrainSetup) break;
        await new Promise(resolve=>setTimeout(resolve,250));
      }
      const name=primary;
      const path="workflows/Refrain/"+name+".json";
      const response=await api.fetchApi("/userdata/"+encodeURIComponent(path));
      if (!response.ok) throw new Error("Open "+path+" from the workflow library.");
      const graph=await response.json();
      if(pick === "engines") {
        // Preserve the former engine comparison without making a Hopper-only setup the default.
        const loaders = graph.nodes.filter(n=>n.type==="RefrainStudio").sort((a,b)=>a.id-b.id);
        if(loaders.length!==3) throw new Error("The engine comparison requires the three original model nodes.");
        ["Auto","Native FP8","Native FP8 + Speed"].forEach((engine,i)=>{
          loaders[i].widgets_values = [i===0?"BF16":"FP8",2,engine,"Standard"];
        });
      }
      if(memoryProfile) {
        const loader=graph.nodes.find(n=>n.type==="RefrainStudio");
        if(!loader)throw new Error("No Refrain Studio loader in this template.");
        loader.widgets_values=["FP8",2,"Native FP8",memoryProfile];
      }
      const label=memoryProfile || (pick==="engines" ? "Engines" : "");
      await app.loadGraphData(graph,true,true,label ? name+" · "+label : name);
      fit();
      const url=new URL(location.href);
      url.searchParams.delete("refrain");
      history.replaceState(history.state,"",url);
    }
    setTimeout(()=>open().catch(e=>console.error("Refrain workflow",e)),1500);
  }
});
