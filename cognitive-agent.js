import { tokenize } from './text.js';
import { searchBM25 } from '../retrieval/bm25.js';
import { calculate, looksLikeMath } from '../reasoning/safe-calculator.js';
import { planCandidates } from '../reasoning/decision-planner.js';

export const DEFAULT_KNOWLEDGE=[
 'پایتخت ایران تهران است','پایتخت فرانسه پاریس است','پایتخت ژاپن توکیو است','بلندترین قله ایران دماوند است',
 'حافظه رویدادی تجربه‌های مشخص را همراه با زمینه و زمان نگه می‌دارد','تثبیت حافظه می‌تواند تجربه‌های تکرارشونده را به دانش فشرده‌تر تبدیل کند',
 'فراشناخت شامل پایش و ارزیابی میزان اطمینان در تصمیم‌گیری است','آب در فشار استاندارد در حدود صد درجه سانتی‌گراد می‌جوشد',
 'نویسنده شاهنامه فردوسی است','بزرگ‌ترین سیاره منظومه شمسی مشتری است','ابن‌سینا نویسنده کتاب قانون در طب است'
];
const fmt=x=>Number(x).toFixed(2);
export class CognitiveAgent {
  constructor({memory,knowledge=DEFAULT_KNOWLEDGE,history={},threshold=.55}){this.memory=memory;this.knowledge=[...knowledge];this.history=history;this.threshold=threshold;}
  addKnowledge(text){const clean=String(text).trim();if(clean&&!this.knowledge.includes(clean))this.knowledge.push(clean);return this.knowledge.length;}
  answer(query){
    const start=performance.now(),trace=[],tokens=tokenize(query),math=looksLikeMath(query),domain=math?'math':'fact';
    trace.push(['M1 · ادراک',`دامنه ${math?'ریاضی':'دانش/حافظه'}؛ ${tokens.length} واژه کلیدی استخراج شد.`]);
    trace.push(['M2–M3 · توجه و حافظه کاری',`${this.memory.working.length}/7 مورد در حافظه کاری نگهداری می‌شود.`]);
    const candidates=[];
    const recalled=this.memory.recall(query,3);
    const bestRecall=recalled[0];
    if(bestRecall&&bestRecall.score>=.42)candidates.push({kind:'recall',answer:bestRecall.item.text,confidence:Math.min(.94,bestRecall.score),source:'memory',detail:bestRecall});
    trace.push(['M4 · حافظه رویدادی/معنایی',bestRecall?`نزدیک‌ترین مورد: «${bestRecall.item.text.slice(0,100)}»؛ امتیاز ${fmt(bestRecall.score)}.`:'مورد مرتبطی در حافظه شخصی پیدا نشد.']);
    if(math){try{candidates.push({kind:'ast',answer:calculate(query),confidence:.98,source:'calculator'});}catch(error){trace.push(['M7 · محاسبه امن',error.message]);}}
    const hits=searchBM25(query,this.knowledge,{limit:3});
    if(hits[0]){const top=hits[0],margin=hits[1]?(top.score-hits[1].score)/Math.max(top.score,1e-9):1;const confidence=Math.min(.91,top.coverage*(.55+.35*Math.min(1,margin)));if(confidence>=.12)candidates.push({kind:'retrieval',answer:top.text,confidence,source:'knowledge',detail:top});}
    trace.push(['M5 · حافظه معنایی و BM25',hits[0]?`بهترین سند: «${hits[0].text}»؛ پوشش واژگانی ${(hits[0].coverage*100).toFixed(0)}٪.`:'سند قابل‌بازیابی پیدا نشد.']);
    trace.push(['M6 · مسیریابی رویه‌ای',math?'مسیر محاسبه امن AST در اولویت است؛ بازیابی به‌عنوان شاهد مکمل بررسی می‌شود.':'مسیر حافظه و بازیابی دانش برای پرسش انتخاب شد.']);
    if(!candidates.length){trace.push(['M8–M10 · پیش‌بینی و برنامه‌ریزی','هیچ نامزد پاسخ معتبری وجود ندارد؛ عامل از پاسخ‌سازی خودداری می‌کند.']);return {answer:null,confidence:0,kind:'abstain',domain,trace,elapsed:performance.now()-start};}
    const ranked=planCandidates(domain,candidates,this.history);
    const chosen=ranked[0];
    trace.push(['M8–M10 · مدل جهان و برنامه‌ریزی',ranked.map(x=>`${x.kind}: برآورد موفقیت ${fmt(x.estimatedSuccess)}؛ سودمندی ${fmt(x.utility)}`).join(' · ')]);
    const confidence=Math.min(chosen.confidence,Math.max(.05,chosen.estimatedSuccess*.65+chosen.confidence*.35));
    const abstain=confidence<this.threshold;
    trace.push(['M11 · کنترل اجرایی',abstain?`اطمینان ${fmt(confidence)} کمتر از آستانه ${fmt(this.threshold)} است؛ پاسخ متوقف شد.`:`پاسخ با اطمینان ${fmt(confidence)} از آستانه عبور کرد.`]);
    trace.push(['M7 · راهبرد پاسخ',`راهبرد منتخب: ${chosen.kind}${abstain?'؛ عدم پاسخ':''}.`]);
    trace.push(['M12 · فراشناخت',`اطمینان تخمینی ${(confidence*100).toFixed(0)}٪؛ این امتیاز کالیبراسیون علمی تضمین‌شده نیست.`]);
    return {answer:abstain?null:chosen.answer,confidence,kind:chosen.kind,domain,trace,elapsed:performance.now()-start,candidates:ranked};
  }
  recordFeedback(result,correct){if(!result||!result.kind||result.kind==='abstain')return;const key=`${result.domain}:${result.kind}`;this.history[key]??={wins:1,losses:1};this.history[key][correct?'wins':'losses']++;}
}
