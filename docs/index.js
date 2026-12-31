"use strict";
const $ = id => document.getElementById(id);
const {samples, models, cases} = JSON.parse($("data").textContent);
const names = {classic:"TF-IDF",llm:"Gemini 3.5 Flash-Lite"};
const examples = {az:"kitablar maraqlı idi amma biraz əzilmişdi",en:"Great quality, but delivery was late.",ru:"Товар отличный, но доставка задержалась."};
const aspects = ["price","quality","delivery","service"];
// Ordered lists: praise, complaint, negation, contrast, and the four aspects.
const lex = {
 az:["əla* yaxşı* maraqlı* gözəl* keyfiyyətli* bəyəndi* münasib* sərfəli* ucuz* möhkəm* vaxtında tez rahat* nəzakətli* razı* tövsiyə","pis* baha* gecik* qüsur* qırıl* sın* kobud* zəif* gec yararsız* əzil* xarab* defekt* narazı* məyus* cırıl* zədəli*","deyil* yox*","amma lakin ancaq halbuki","qiymət* məbləğ* endirim* baha* ucuz* manat* ödəniş*","məhsul* keyfiyyət* material* parça* kitab* əzil* qablaşdır* defekt* qüsur* xarab*","çatdırıl* kuryer* bağlama* paket* göndəriş* sifariş*","xidmət* dəstək* operator* satıcı* qaytar*"],
 en:["great excellent amazing good sturdy comfortable fast quick helpful friendly cheap reasonable fair lov* perfect timely interest* engag* enjoy* satisf* recommend*","bad awful terrible poor late delay* slow broken damage* dent* crush* tear torn flimsy expensive overpriced rude useless lost defect* disappoint* frustrat*","not no never isn't wasn't aren't weren't didn't don't doesn't can't couldn't","but however although though yet whereas except","price* cost* expensive cheap discount* overpriced fee* pay* paid","quality product* fabric* material* item* build book* dent* crush* packag* defect*","deliver* courier* parcel* ship* package* order*","service support staff agent* refund* return* seller*"],
 ru:["отличн* хорош* прекрасн* понравил* качественн* прочн* крепк* удобн* быстр* вовремя вежлив* доступн* дешёв* дешев* интересн* увлекательн* довол* рекоменд*","плох* ужасн* отвратительн* дорог* задерж* опозд* медленн* сломан* сломал* груб* поврежд* помят* мят* испорч* брак* дефект* недовол* разочар*","не нет никогда","но однако зато хотя","цен* скидк* стоимост* сумм* дорог* дешев* дешёв* оплат*","товар* качеств* материал* ткан* издел* книг* помят* мят* упаков* дефект* брак*","достав* курьер* посыл* отправлен* привез* заказ*","сервис* поддерж* оператор* сотрудник* возврат* продав*"]
};
for (const key of Object.keys(lex)) lex[key] = lex[key].map(list => list.split(" "));
const has = (word, list) => list.some(x => x.endsWith("*") ? word.startsWith(x.slice(0,-1)) : word === x);
const tone = signs => signs.includes(1) ? signs.includes(-1) ? "mixed" : "positive" : signs.includes(-1) ? "negative" : "neutral";
function analyze(text, selected) {
 const words = [...text.matchAll(/[\p{L}\p{M}]+(?:['’][\p{L}\p{M}]+)*/gu)].map(m => ({
   word:m[0].normalize("NFC").replaceAll("’","'").toLowerCase(), start:m.index,end:m.index+m[0].length
 }));
 const votes = key => words.filter(w => lex[key].some(list => has(w.word,list))).length;
 const lang = selected !== "auto" ? selected : /\p{Script=Cyrillic}/u.test(text) ? "ru" :
   /[əıİğşçöüƏĞŞÇÖÜ]/u.test(text) || votes("az") > votes("en") ? "az" : "en";
 const [good,bad,negation,contrast,...categories] = lex[lang];
 if(lang==="az")for(const word of words)word.word=text.slice(word.start,word.end).normalize("NFC").toLocaleLowerCase("az");
 const clauses = [[]];
 for (const word of words) {
   const clause = clauses.at(-1), last = clause.at(-1);
   if (has(word.word,contrast)) { if (last) clauses.push([]); continue; }
   if (last && /[.!?;,\n]/.test(text.slice(last.end,word.start))) clauses.push([]);
   clauses.at(-1).push(word);
 }
 const signs=[], spans=[], hits=new Map();
 for (const clause of clauses) {
   const cues=clause.flatMap((w,i)=>{
     const sign=has(w.word,good)?1:has(w.word,bad)?-1:0;
     if (!sign) return [];
     // Scope negation to nearby words and stop at another sentiment cue.
     const before=[];
     for(let j=i-1;j>=Math.max(0,i-3);j--){
       const previous=clause[j];
       if(has(previous.word,good)||has(previous.word,bad)||/[,:]/.test(text.slice(previous.end,clause[j+1].start)))break;
       if(has(previous.word,negation) && !["only","только"].includes(clause[j+1].word))before.unshift(previous);
     }
     const after=lang==="az" && clause[i+1] && has(clause[i+1].word,negation) ? clause[i+1] : null;
     const polarity=(before.length+Number(Boolean(after)))%2?-sign:sign;
     const weight=has(w.word,["əla*","xarab*","awful","excellent","terrible","отличн*","ужасн*"])?1.4:1;
     return [{i,sign:polarity,weight,kind:polarity>0?"positive":"negative",start:before[0]?.start??w.start,end:after?.end??w.end}];
   });
   signs.push(...cues.map(c=>c.sign));spans.push(...cues);
   const mentions=clause.flatMap((w,i)=>aspects.flatMap((a,j)=>has(w.word,categories[j])?[{...w,i,aspect:a}]:[]));
   for(const m of mentions){
     const near=cues.filter(c=>Math.abs(c.i-m.i)<=5 && !mentions.some(o=>o.aspect!==m.aspect && Math.abs(c.i-o.i)<Math.abs(c.i-m.i)));
     const match={start:Math.min(m.start,...near.map(c=>c.start)),end:Math.max(m.end,...near.map(c=>c.end)),signs:near.map(c=>c.sign),kind:"aspect"};
     if(!hits.has(m.aspect))hits.set(m.aspect,[]);
     hits.get(m.aspect).push(match);spans.push(match);
   }
 }
 const weight=spans.reduce((sum,span)=>sum+(span.weight??0),0);
 return {lang,overall:tone(signs),spans,strength:weight?Math.min(.88,.45+.095*weight+.025*hits.size):0,
   aspects:[...hits].map(([aspect,ms])=>({aspect,sentiment:tone(ms.flatMap(m=>m.signs)),quotes:[...new Set(ms.map(m=>text.slice(m.start,m.end)))]}))};
}
function el(tag,text,cls){
 const n=document.createElement(tag);
 if(text!==undefined)n.textContent=text;
 if(cls)n.className=cls;
 return n;
}
const colors=["positive","negative","neutral","mixed"];
const pill=(text,label=text)=>el("span",text,"pill "+(colors.includes(label)?label:""));
function action(text,handle){
 const b=el("button",text);b.type="button";b.addEventListener("click",handle);return b;
}
function bar(value){
 const t=el("div",undefined,"track"),f=el("span",undefined,"fill");
 t.setAttribute("aria-hidden","true");f.style.width=100*value+"%";t.append(f);return t;
}
function evidence(list){
 const area=el("div");
 if(!list.length)area.append(el("small","No aspects detected."));
 for(const a of list){
   const row=el("div",undefined,"aspect");
   if(a.quotes){
     const details=el("details"), summary=el("summary");
     summary.append(pill(a.aspect+" · "+a.sentiment,a.sentiment));
     details.append(summary,...a.quotes.map(q=>el("div","“"+q+"”")));
     row.append(details);
   }else row.append(pill(a.aspect+" · "+a.sentiment,a.sentiment),el("div","“"+a.evidence+"”"));
   area.append(row);
 }
 return area;
}
function highlighted(text,spans){
 const quote=el("blockquote");
 const boundaries=[...new Set([0,text.length,...spans.flatMap(s=>[s.start,s.end])])].sort((a,b)=>a-b);
 for(let i=0;i<boundaries.length-1;i++){
   const start=boundaries[i],end=boundaries[i+1], fragment=text.slice(start,end);
   const covering=spans.filter(s=>s.start<=start && s.end>=end);
   const active=covering.find(s=>s.sign)??covering[0];
   quote.append(active?el("mark",fragment,active.kind):fragment);
 }
 return quote;
}
function runPreview(){
 const text=$("input").value.trim();
 if(!text){$("preview").replaceChildren(el("p","Enter a review first."));return;}
 const r=analyze(text,$("preview-language").value), panel=el("div",undefined,"result");
 panel.append(pill(r.overall),pill(r.lang.toUpperCase()),
   el("small",r.strength?"Rule confidence "+Math.round(r.strength*100)+"% · heuristic":"No sentiment cues matched."),
   bar(r.strength),highlighted(text,r.spans),evidence(r.aspects));
 $("preview").replaceChildren(panel);
}
$("tester").addEventListener("submit",e=>{e.preventDefault();runPreview();});
$("input").addEventListener("keydown",e=>{if(e.key==="Enter"&&(e.ctrlKey||e.metaKey)){e.preventDefault();runPreview();}});
for(const [lang,text] of Object.entries(examples))$("chips").append(action(lang.toUpperCase()+" sample",()=>{
 $("preview-language").value=lang;$("input").value=text;runPreview();
}));
for(const [key,name] of Object.entries(names)){
 const value=models[key].macro_f1,card=el("div",undefined,"card kpi"),count=el("strong",value.toFixed(4));
 card.append(el("small",name),count,bar(value));$("kpis").append(card);
 if(!matchMedia("(prefers-reduced-motion: reduce)").matches){
   const start=performance.now();
   function tick(now){const progress=Math.min(1,(now-start)/420);count.textContent=(value*(1-(1-progress)**3)).toFixed(4);if(progress<1)requestAnimationFrame(tick);}
   requestAnimationFrame(tick);
 }
}
function wasError(row){
 const gold=row.gold_aspects;
 return [$("error-model").value].some(k=>{
   const r=row[k];
   return r.uncertain || r.tone!==row.gold_overall || r.aspects.length!==Object.keys(gold).length || r.aspects.some(a=>gold[a.aspect]!==a.sentiment);
 });
}
function reviewDetails(row){
 const d=el("details"),s=el("summary"),body=el("div",undefined,"grid");
 s.append(el("strong",row.lang.toUpperCase()+" · "+row.id+"  "),row.text,
   el("small","Gold: "+row.gold_overall+" · TF-IDF: "+row.classic.tone+" · Gemini: "+row.llm.tone));
 d.append(s);
 d.addEventListener("toggle",()=>{
   if(!d.open||body.childElementCount)return;
   for(const [key,name] of Object.entries(names)){
     const r=row[key],panel=el("article",undefined,"card result");
     panel.append(el("h3",name),pill(r.tone),pill(r.uncertain?"Flagged":"Accepted"),
       el("small",(100*r.confidence).toFixed(1)+"% confidence · cutoff "+models[key].threshold.toFixed(key==="llm"?2:4)),
       bar(r.confidence),evidence(r.aspects));body.append(panel);
   }
   d.append(body);
 });
 return d;
}
let filter="all";
function renderReviews(){
 const q=$("search").value.trim().toLowerCase();
 const rows=samples.filter(s=>(filter==="all"||s.lang===filter)&&
   (!q||(s.id+" "+s.text).toLowerCase().includes(q))&&(!$("errors").checked||wasError(s)));
 $("count").textContent=rows.length+" / "+samples.length+" reviews";
 const list=el("div",undefined,"results");
 if(rows.length)list.append(...rows.map(reviewDetails));else list.append(el("p","No matching reviews."));
 $("reviews").replaceChildren(list);
}
for(const key of ["all","az","en","ru"]){
 const b=action(key==="all"?"All":key.toUpperCase(),()=>{
   filter=key;
   for(const sibling of $("filters").children)sibling.setAttribute("aria-pressed",String(sibling===b));
   renderReviews();
 });
 b.setAttribute("aria-pressed",String(key==="all"));$("filters").append(b);
}
$("search").addEventListener("input",renderReviews);
$("errors").addEventListener("change",renderReviews);
$("error-model").addEventListener("change",renderReviews);
renderReviews();
function labeled(text){
 const box=el("div");
 for(const piece of text.split(/\b(positive|negative|neutral|mixed)\b/gi)){
   const lower=piece.toLowerCase();box.append(colors.includes(lower)?pill(lower):piece);
 }
 return box;
}
for(const [review,gold,observed,why] of cases){
 const d=el("details"),grid=el("div",undefined,"grid result");
 d.append(el("summary",review.replaceAll(String.fromCharCode(96),"").trim()));
 for(const [title,value] of [["Expected",gold],["Predicted",observed]]){
   const panel=el("div",undefined,"card");panel.append(el("h3",title),labeled(value.trim()));grid.append(panel);
 }
 d.append(grid,el("p",why.trim(),"muted note"));$("cases").append(d);
}
