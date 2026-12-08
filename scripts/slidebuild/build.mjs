// Uses the bundled Artifact Tool. Supply its node_modules directory as argument 1.
import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
import {fileURLToPath,pathToFileURL} from 'node:url';
const require = createRequire(path.join(process.argv[2], '_entry.cjs'));
process.env.RUNTIME_NODE_MODULES=process.argv[2];
const {Presentation,PresentationFile}=await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const ROOT=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../..');
const SKILL='C:/Users/sansk/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations';
const {defineLayoutSlot,fillLayoutSlot,addSlideNumber}=await import(pathToFileURL(SKILL+'/container_tools/native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs,finalizePresentation}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs'));
const a=JSON.parse(await fs.readFile(ROOT+'/results/audit.json','utf8'));
const m=JSON.parse(await fs.readFile(ROOT+'/results/metrics.json','utf8'));
const build=ROOT+'/tmp/slides';await fs.mkdir(build,{recursive:true});
const p=Presentation.create({slideSize:{width:1280,height:720}});
const font='Arial';
const master=p.masters.add('Research body');
const layout=p.layouts.add('Research results');layout.setParentLayoutId(master.id);
const title=defineLayoutSlot(layout,{name:'Title',type:'title',index:0,position:{left:64,top:44,width:1152,height:75},style:{fontFamily:font,fontSize:'30pt',bold:true,color:'#193238'}});
const sub=defineLayoutSlot(layout,{name:'Subtitle',type:'subtitle',index:1,position:{left:64,top:129,width:1152,height:65},style:{fontFamily:font,fontSize:'18pt',color:'#536B71'}});
addSlideNumber(master,{position:{left:1170,top:665,width:45,height:25},style:{fontFamily:font,fontSize:'11pt',color:'#536B71'}});
function txt(slide,name,text,x,y,w,h,size=22,color='#193238',bold=false){const sh=slide.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=text;sh.text.style={fontFamily:font,fontSize:`${size}pt`,color,bold,insets:0};return sh;}
function bodySlide(head,subtitle,source,cues){const s=p.slides.add({layoutId:layout.id});s.background.fill='#FFFFFF';fillLayoutSlot(s,title,head);fillLayoutSlot(s,sub,subtitle);txt(s,'Source',source,64,652,1080,35,10,'#536B71');s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources:[source]});return s;}
function panel(s,heading,copy,x=64,y=230,w=520){txt(s,'Panel heading',heading,x,y,w,42,23,'#147B80',true);txt(s,'Body',copy,x,y+60,w,310,21);}
function table(s,heads,rows,y=235,width=1152){const vals=[heads,...rows];const t=s.tables.add({rows:vals.length,columns:heads.length,left:64,top:y,width,height:Math.min(350,vals.length*65),values:vals});t.borders.assign({fill:'#D9D9D9',width:1,style:'solid'});for(let i=0;i<vals.length;i++)for(let j=0;j<heads.length;j++){const c=t.getCell(i,j);c.fill=i===0?'#143B40':i%2?'#F1F6F6':'#FFFFFF';c.text.style={fontFamily:font,fontSize:'18pt',color:i===0?'#FFFFFF':'#193238',bold:i===0};}return t;}
const cover=p.slides.add();cover.background.fill='#143B40';
txt(cover,'Title','Smart water consumption\nand leakage detection',72,160,1100,190,42,'#FFFFFF',true);
txt(cover,'Subtitle','A reproducible Python prototype with an interactive dashboard',72,390,1080,80,24,'#DBECEB');
txt(cover,'Audience','AIM 8920 Applied Project\nMohammed Salem Alnaqbi / 215771',72,530,1050,70,19,'#DBECEB');
cover.speakerNotes.text=makeSpeakerNotesParagraphs({cues:['Introduce the research question: can sensor readings help prioritize investigation? Explain that the dataset is synthetic before presenting results.'],sources:[a.source]});
let s=bodySlide('The prototype classifies synthetic pipeline readings','The full building-consumption objective still requires real time-stamped meter data','Source: supplied proposal; Talha97s, Kaggle dataset description',['State the implemented scope clearly. No DEWA operational data or utility integration was used.']);
panel(s,'Business decision','Which readings should a maintenance team investigate?\n\nA useful alert must lead to a verified observation and an appropriate repair.');
panel(s,'Evidence boundary','No timestamps or measured repair outcomes.\n\nNo seven-month history, future lead time or actual water savings can be established.',690,230,510);
s=bodySlide('The source has 5,000 rows and 13 columns','Six sensor inputs predict one binary label','Source: raw CSV audit, results/audit.json',['Explain the difference between source columns and model inputs. The two downloaded CSVs are versions of the same data.']);
table(s,['Item','Verified result'],[['Rows / source columns','5,000 / 13'],['Leak / normal labels','323 / 4,677'],['Model inputs','Pressure, flow, temperature, vibration, RPM, hours'],['Excluded inputs','Zone, block, pipe, location code and coordinates'],['Time coverage','Not supplied']]);
s=bodySlide('The audit found no missing cells or exact duplicates','Validation and a cleaning log were still necessary','Source: results/cleaning_log.csv and audit.json',['Unusual readings may be leak signals. Avoid inventing cleaning work or deleting extremes simply to improve scores.']);
panel(s,'Checks performed','Required fields and numeric types\nFinite and nonnegative readings\nBinary target and geographic bounds\nMissing values and exact duplicates');
panel(s,'Decisions recorded','Retain all 5,000 valid observations\nKeep plausible statistical extremes\nUse the unit-labelled CSV only\nPreserve the original source and checksum',690,230,510);
s=bodySlide('Complete location codes stay in separate splits','Training fits the model; validation chooses the threshold; test reports the result','Source: results/audit.json; water/pipeline.py',['No chronology can be manufactured. Grouped splitting reduces reuse of simulated locations but does not validate the generator.']);
table(s,['Split','Rows','Leak labels','Location codes'],Object.entries(a.split).map(([k,v])=>[k,String(v.rows),String(v.positive),String(v.locations)]));
s=bodySlide('XGBoost detects 67 of 68 test leak labels','It misses one leak label and raises one false alert','Source: results/metrics.json, held-out test set of 989 rows',['Explain each denominator. Scores describe synthetic labels and are not calibrated real-world probabilities.']);
table(s,['Model','Precision','Recall','F1'],Object.entries(m.test).map(([name,v])=>[name.replaceAll('_',' '),(v.precision*100).toFixed(2)+'%',(v.recall*100).toFixed(2)+'%',v.f1.toFixed(4)]));
txt(s,'Interpretation','The shallow tree performs slightly better. Keep it in the pilot comparison.',64,550,1120,60,23,'#147B80',true);
s=bodySlide('Pressure and flow dominate the fitted model','Permutation importance measures dependence within the validation sample','Source: results/metrics.json, validation permutation importance',['These are associations with synthetic labels. They do not establish causal physical effects.']);
table(s,['Sensor feature','Mean F1 decrease'],m.feature_importance.slice(0,4).map(v=>[v.feature,v.importance.toFixed(4)]));
txt(s,'Qualification','Simple rule-generated labels can produce very high scores.',64,575,1130,50,23,'#147B80',true);
s=bodySlide('The dashboard supports inspection and explanation','Streamlit dashboard; optional React interface with a Python API','Source: app.py; dashboard/src/main.jsx; water/api.py',['Demonstrate the default test partition, select a zone and possible-leak status, export CSV and try a reading. The explorer threshold does not rewrite fixed test metrics.']);
panel(s,'Explore evidence','Frozen test scores and model comparison\nZone and split filters\nPressure-flow scatter and feature importance\nPaginated inspection queue and CSV export');
panel(s,'Try a prediction','Enter six sensor values\nInspect the model score and threshold\nReview training-range warnings\nTreat the result as a prompt to investigate',690,230,510);
s=bodySlide('A field pilot must establish operational value','Compare the shallow tree, XGBoost and existing rules on verified incidents','Source: project recommendations; Rajan and Li (2025), doi:10.3390/smartcities8030078',['Synthetic metrics cannot determine real deployment value. Avoid promising saved water before observations establish it.']);
panel(s,'Pilot evidence','Time-stamped real sensor readings\nVerified leak and repair outcomes\nInspection workload and incident costs\nPerformance on future periods');
panel(s,'Illustrative economics','Assumed annual benefit: AED 15,000\nRecurring cost: AED 10,000\nSetup cost: AED 15,000\nSimplified payback: 3 years\n\nAll figures are assumptions, not measured ROI.',690,230,510);
s=bodySlide('The next step is a controlled real-data pilot','The prototype is complete; field effectiveness remains to be established','Source: project findings; United Nations, 2026 UN Water Conference',['Connect the work to SDG 6 and the Abu Dhabi conference on 8–10 December 2026. Context does not imply endorsement. Explain why the synthetic dataset limits transfer to DEWA buildings.']);
panel(s,'Delivered','Runnable Python workflow\nSelf-contained Colab notebook\nStreamlit and React dashboards\nAudit, cleaning log and test evidence\nReport and presentation');
panel(s,'Before operational use','Confirm the revised dataset scope\nObtain authorized real data\nAgree investigation and evaluation criteria\nValidate savings and staff workload\nIntroduce appropriate hosting controls',690,230,510);
await (await PresentationFile.exportPptx(p)).save(build+'/candidate.pptx');
for(let i=0;i<p.slides.items.length;i++){
 const blob=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(build+`/slide-${i+1}.png`,new Uint8Array(await blob.arrayBuffer()));
}
const pdf=await p.export({format:'pdf'});await fs.writeFile(ROOT+'/report/Presentation.pdf',new Uint8Array(await pdf.arrayBuffer()));
const final=ROOT+'/report/Presentation.pptx';
await finalizePresentation({workspaceDir:ROOT,candidatePath:build+'/candidate.pptx',finalPath:final,
 pythonExecutable:process.argv[3],integrityValidatorPath:SKILL+'/container_tools/inspect_presentation_package_integrity.py',layoutValidatorPath:SKILL+'/container_tools/inspect_presentation_layout_geometry.py',layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',...[3,5,6,7].flatMap(n=>['--require-native-table-slide',String(n)])],fontPolicy:{basis:'design',families:[font]},requiredNativeTableOwnerSlides:[3,5,6,7],requiredNativeChartOwnerSlides:[],verifyArtifactToolImport:true,receiptPath:build+'/validation.json'});
console.log('Created 10-slide presentation with native tables and speaker notes.');
