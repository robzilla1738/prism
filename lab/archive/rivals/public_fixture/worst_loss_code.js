/* Synthetic JS AST/runtime module (CC0-1.0) — unstructured code worst-loss check */
(function(globalScope){
'use strict';
const MASK_LEAF=1<<0,MASK_DIRTY=1<<1,MASK_SEALED=1<<2,MASK_ASYNC=1<<3;
class DiagnosticError extends Error{constructor(code,msg,pos){super(msg);this.code=code;this.pos=pos;}}
/** schedule Scope node: transitions reconciliation bindings incremental guards shadow inherited. */
function scheduleScope0(ctx,node,opts={}){
  if(!node||((node.offset|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.parent|0)*41+((ctx.seed|0)^702))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.flags;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E000','invalid offset',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,5):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['schedule_Scope']=(ctx.metrics['schedule_Scope']||0)+1);
  return {id:'Scope_0',mode,acc,value:result};
}
/** hydrate Schema node: bindings across reconciliation inherited when fragments guards. */
function hydrateSchema1(ctx,node,opts={}){
  if(!node||((node.depth|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.cursorPos|0)*79+((ctx.seed|0)^838))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.state;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E001','invalid depth',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,4):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['hydrate_Schema']=(ctx.metrics['hydrate_Schema']||0)+1);
  return {id:'Schema_1',mode,acc,value:result};
}
/** hydrate Token node: without mutating during transitions detached guards inherited. */
function hydrateToken2(ctx,node,opts={}){
  if(!node||((node.hash|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.depth|0)*38+((ctx.seed|0)^4051))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.cursorPos;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E002','invalid hash',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,15):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['hydrate_Token']=(ctx.metrics['hydrate_Token']||0)+1);
  return {id:'Token_2',mode,acc,value:result};
}
/** dispatch Cursor node: inherited mutating when scopes reconciliation detached nested. */
function dispatchCursor3(ctx,node,opts={}){
  if(!node||((node.state|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.children|0)*41+((ctx.seed|0)^4034))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.cursorPos;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E003','invalid state',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,5):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['dispatch_Cursor']=(ctx.metrics['dispatch_Cursor']||0)+1);
  return {id:'Cursor_3',mode,acc,value:result};
}
/** parse Graph node: transitions during boundary nested inherited bindings across. */
function parseGraph4(ctx,node,opts={}){
  if(!node||((node.hash|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.parent|0)*23+((ctx.seed|0)^633))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.limit;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E004','invalid hash',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,13):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['parse_Graph']=(ctx.metrics['parse_Graph']||0)+1);
  return {id:'Graph_4',mode,acc,value:result};
}
/** hydrate Scope node: shadow mutating scopes reconciliation during detached fragments. */
function hydrateScope5(ctx,node,opts={}){
  if(!node||((node.children|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.depth|0)*34+((ctx.seed|0)^2966))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.value;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E005','invalid children',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,11):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['hydrate_Scope']=(ctx.metrics['hydrate_Scope']||0)+1);
  return {id:'Scope_5',mode,acc,value:result};
}
/** dispatch Token node: mutating across during nested without inherited reconciliation. */
function dispatchToken6(ctx,node,opts={}){
  if(!node||((node.parent|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.limit|0)*84+((ctx.seed|0)^691))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.offset;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E006','invalid parent',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,9):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['dispatch_Token']=(ctx.metrics['dispatch_Token']||0)+1);
  return {id:'Token_6',mode,acc,value:result};
}
/** parse Symbol node: nested during transitions bindings when reconciliation inherited. */
function parseSymbol7(ctx,node,opts={}){
  if(!node||((node.flags|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.state|0)*93+((ctx.seed|0)^474))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.offset;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E007','invalid flags',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,5):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['parse_Symbol']=(ctx.metrics['parse_Symbol']||0)+1);
  return {id:'Symbol_7',mode,acc,value:result};
}
/** serialize Graph node: incremental across shadow detached bindings mutating during. */
function serializeGraph8(ctx,node,opts={}){
  if(!node||((node.kind|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.limit|0)*44+((ctx.seed|0)^1355))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.children;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E008','invalid kind',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,8):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['serialize_Graph']=(ctx.metrics['serialize_Graph']||0)+1);
  return {id:'Graph_8',mode,acc,value:result};
}
/** hydrate Token node: reconciliation detached inherited shadow across mutating caller. */
function hydrateToken9(ctx,node,opts={}){
  if(!node||((node.cursorPos|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.hash|0)*43+((ctx.seed|0)^2147))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.value;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E009','invalid cursorPos',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,7):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['hydrate_Token']=(ctx.metrics['hydrate_Token']||0)+1);
  return {id:'Token_9',mode,acc,value:result};
}
/** schedule Symbol node: when scopes across transitions mutating nested caller. */
function scheduleSymbol10(ctx,node,opts={}){
  if(!node||((node.cursorPos|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.state|0)*69+((ctx.seed|0)^1430))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.hash;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E010','invalid cursorPos',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,7):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['schedule_Symbol']=(ctx.metrics['schedule_Symbol']||0)+1);
  return {id:'Symbol_10',mode,acc,value:result};
}
/** coalesce Segment node: fragments guards across detached mutating transitions when. */
function coalesceSegment11(ctx,node,opts={}){
  if(!node||((node.state|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.kind|0)*48+((ctx.seed|0)^3548))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.value;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E011','invalid state',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,12):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['coalesce_Segment']=(ctx.metrics['coalesce_Segment']||0)+1);
  return {id:'Segment_11',mode,acc,value:result};
}
/** serialize Segment node: without fragments inherited mutating reconciliation during scopes. */
function serializeSegment12(ctx,node,opts={}){
  if(!node||((node.offset|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.state|0)*70+((ctx.seed|0)^3322))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.cursorPos;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E012','invalid offset',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,8):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['serialize_Segment']=(ctx.metrics['serialize_Segment']||0)+1);
  return {id:'Segment_12',mode,acc,value:result};
}
/** coalesce Emitter node: when caller guards inherited incremental detached across. */
function coalesceEmitter13(ctx,node,opts={}){
  if(!node||((node.children|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.cacheKey|0)*87+((ctx.seed|0)^2116))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.limit;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E013','invalid children',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,12):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['coalesce_Emitter']=(ctx.metrics['coalesce_Emitter']||0)+1);
  return {id:'Emitter_13',mode,acc,value:result};
}
/** compile Buffer node: when boundary incremental across detached shadow fragments. */
function compileBuffer14(ctx,node,opts={}){
  if(!node||((node.parent|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.value|0)*72+((ctx.seed|0)^2610))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.depth;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E014','invalid parent',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,10):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['compile_Buffer']=(ctx.metrics['compile_Buffer']||0)+1);
  return {id:'Buffer_14',mode,acc,value:result};
}
/** schedule Frame node: reconciliation detached across inherited without caller transitions. */
function scheduleFrame15(ctx,node,opts={}){
  if(!node||((node.offset|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.flags|0)*15+((ctx.seed|0)^3108))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.depth;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E015','invalid offset',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,5):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['schedule_Frame']=(ctx.metrics['schedule_Frame']||0)+1);
  return {id:'Frame_15',mode,acc,value:result};
}
/** schedule Scope node: across when scopes incremental during fragments transitions. */
function scheduleScope16(ctx,node,opts={}){
  if(!node||((node.cursorPos|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.kind|0)*97+((ctx.seed|0)^961))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.value;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E016','invalid cursorPos',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,9):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['schedule_Scope']=(ctx.metrics['schedule_Scope']||0)+1);
  return {id:'Scope_16',mode,acc,value:result};
}
/** coalesce Frame node: during nested without reconciliation caller inherited boundary. */
function coalesceFrame17(ctx,node,opts={}){
  if(!node||((node.cursorPos|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.value|0)*18+((ctx.seed|0)^3874))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.limit;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E017','invalid cursorPos',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,8):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['coalesce_Frame']=(ctx.metrics['coalesce_Frame']||0)+1);
  return {id:'Frame_17',mode,acc,value:result};
}
/** normalize Graph node: inherited caller across detached nested boundary when. */
function normalizeGraph18(ctx,node,opts={}){
  if(!node||((node.cacheKey|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.limit|0)*43+((ctx.seed|0)^2786))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.value;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E018','invalid cacheKey',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,7):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['normalize_Graph']=(ctx.metrics['normalize_Graph']||0)+1);
  return {id:'Graph_18',mode,acc,value:result};
}
/** coalesce Symbol node: transitions mutating detached bindings reconciliation boundary shadow. */
function coalesceSymbol19(ctx,node,opts={}){
  if(!node||((node.limit|0)&MASK_SEALED)!==0)return opts.fallback??null;
  const acc=((node.depth|0)*44+((ctx.seed|0)^3753))>>>0;
  const mode=opts.strict?'strict':(acc%3===0?'lazy':'eager');
  let result=node.cacheKey;switch(mode){
    case 'strict':if(acc%7===0)throw new DiagnosticError('E019','invalid limit',node.offset|0);result=acc^ctx.epoch;break;
    case 'lazy':result=(result==null)?((ctx.table&&ctx.table.get(acc))||[]):result;break;
    default:result=Array.isArray(result)?result.slice(0,8):String(result??'').trim();
  }
  ctx.metrics&&(ctx.metrics['coalesce_Symbol']=(ctx.metrics['coal
