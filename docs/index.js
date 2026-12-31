"use strict";
const $ = id => document.getElementById(id);
const {samples, models, cases} = JSON.parse($("data").textContent);
const names = {classic:"TF-IDF",llm:"Gemini 3.5 Flash-Lite"};
const examples = {az:"Məhsul əladır, amma çatdırılma gecikdi.",en:"Great quality, but delivery was late.",ru:"Товар отличный, но доставка задержалась."};
const aspects = ["price","quality","delivery","service"];
// Ordered lists: praise, complaint, negation, contrast, and the four aspects.
const lex = {
 az:["əla* yaxşı* keyfiyyətli* bəyəndim münasib* sərfəli* ucuz* möhkəm* vaxtında tez rahat* nəzakətli*","pis* baha* gecik* qüsur* qırıl* sın* kobud* zəif* gec yararsız*","deyil yox","amma lakin ancaq halbuki","qiymət* məbləğ* endirim* baha* ucuz* manat*","məhsul* keyfiyyət* material* parça*","çatdırıl* kuryer* bağlama* paket* göndəriş*","xidmət* dəstək* operator* satıcı* qaytar*"],
 en:["great excellent amazing good sturdy comfortable fast quick helpful friendly cheap reasonable fair love loved perfect timely","bad awful terrible poor late delayed slow broken damaged flimsy expensive overpriced rude useless lost","not no never isn't wasn't aren't weren't didn't don't doesn't can't couldn't","but however although though yet whereas except","price* cost* expensive cheap discount* overpriced fee*","quality product* fabric* material* item* build","deliver* courier* parcel* ship* package*","service support staff agent* refund* return*"],
 ru:["отличн* хорош* прекрасн* понравил* качественн* прочн* крепк* удобн* быстр* вовремя вежлив* доступн* дешёв* дешев*","плох* ужасн* отвратительн* дорог* задерж* опозд* медленн* сломан* сломал* груб* поврежд*","не нет никогда","но однако зато хотя","цен* скидк* стоимост* сумм* дорог* дешев* дешёв*","товар* качеств* материал* ткан* издел*","достав* курьер* посыл* отправлен* привез*","сервис* поддерж* оператор* сотрудник* возврат*"]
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
   /[əığşçöü]/iu.test(text) || votes("az") > votes("en") ? "az" : "en";
 const [good,bad,negation,contrast,...categories] = lex[lang];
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
     const before=clause.slice(Math.max(0,i-3),i).filter(t=>has(t.word,negation));
     const after=lang==="az" && clause[i+1]?.word==="deyil" ? clause[i+1] : null;
     return [{i,sign:(before.length+Number(Boolean(after)))%2?-sign:sign,start:before[0]?.start??w.start,end:after?.end??w.end}];
   });
   signs.push(...cues.map(c=>c.sign));spans.push(...cues);
   const mentions=clause.flatMap((w,i)=>aspects.flatMap((a,j)=>has(w.word,categories[j])?[{...w,i,aspect:a}]:[]));
   for(const m of mentions){
     const near=cues.filter(c=>Math.abs(c.i-m.i)<=5 && !mentions.some(o=>o.aspect!==m.aspect && Math.abs(c.i-o.i)<Math.abs(c.i-m.i)));
     const match={start:Math.min(m.start,...near.map(c=>c.start)),end:Math.max(m.end,...near.map(c=>c.end)),signs:near.map(c=>c.sign)};
     if(!hits.has(m.aspect))hits.set(m.aspect,[]);
     hits.get(m.aspect).push(match);spans.push(match);
   }
 }
 return {lang,overall:tone(signs),spans,strength:signs.length?Math.min(.88,.5+.075*signs.length+.04*hits.size):0,
   aspects:[...hits].map(([aspect,ms])=>({aspect,sentiment:tone(ms.flatMap(m=>m.signs)),evidence:[...new Set(ms.map(m=>text.slice(m.start,m.end)))].join(" … ")}))};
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
   row.append(pill(a.aspect+" · "+a.sentiment,a.sentiment),el("div","“"+a.evidence+"”"));area.append(row);
 }
 return area;
}
function highlighted(text,spans){
 const quote=el("blockquote"),ranges=[];
 for(const s of [...spans].sort((a,b)=>a.start-b.start)){
   const last=ranges.at(-1);
   if(last && s.start<=last.end)last.end=Math.max(last.end,s.end);
   else ranges.push({start:s.start,end:s.end});
 }
 let offset=0;
 for(const {start,end} of ranges){quote.append(text.slice(offset,start),el("mark",text.slice(start,end)));offset=end;}
 quote.append(text.slice(offset));return quote;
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
