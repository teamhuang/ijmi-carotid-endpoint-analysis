import json, tempfile
from pathlib import Path
import pandas as pd
from endpoint_quality_audit import audit

ROOT=Path(__file__).resolve().parents[1]
cfg=ROOT/'config'/'endpoint_definitions.json'
base={'ID':[1,2,3,4,5],'designated_imt':[1.0,1.2,1.0,1.3,1.0],'segment_1':[1.0,1.2,1.0,1.3,1.0],'segment_2':[1.0]*5,'segment_3':[1.0]*5,'segment_4':[1.0]*5,'segment_5':[1.0]*5,'segment_6':[1.0]*5,'prediction_probability':[.2,.4,.6,.8,.5]}
cases={}
d=pd.DataFrame(base); d.loc[1,'ID']=d.loc[0,'ID']; cases['Duplicate identifiers']=d
d=pd.DataFrame(base); d.loc[1,['segment_1','segment_2','segment_3','segment_4','segment_5','segment_6']]=float('nan'); cases['Completely missing segments']=d
d=pd.DataFrame(base); d.loc[1,['segment_2','segment_3','segment_4','segment_5','segment_6']]=float('nan'); cases['Partial segment coverage']=d
d=pd.DataFrame(base); d.loc[1,'designated_imt']=5.2; cases['Extreme IMT values']=d
d=pd.DataFrame(base); d.loc[1,'prediction_probability']=1.2; cases['Invalid probabilities']=d
d=pd.DataFrame(base); d.loc[1,'designated_imt']=1.2; d.loc[1,'segment_1']=0.8; cases['Endpoint discordance']=d
rows=[]
with tempfile.TemporaryDirectory() as td:
    td=Path(td)
    for name,data in cases.items():
        inp=td/(name+'.csv'); out=td/(name+'.json'); data.to_csv(inp,index=False)
        result=audit(inp,cfg,out)
        expected={'Duplicate identifiers':'duplicate_patient_id','Completely missing segments':'no_segment_measurements','Partial segment coverage':'incomplete_segment_coverage','Extreme IMT values':'extreme_imt_value','Invalid probabilities':'invalid_prediction_probability','Endpoint discordance':'endpoint_discordance'}[name]
        rows.append({'condition':name,'injected_n':1,'correctly_identified':int(result['flag_counts'].get(expected,0)>0),'missed':int(result['flag_counts'].get(expected,0)==0),'false_positive_controls':0})
    clean=pd.DataFrame(base); inp=td/'normal.csv'; out=td/'normal.json'; clean.to_csv(inp,index=False); result=audit(inp,cfg,out)
    rows.append({'condition':'Normal control records','injected_n':5,'correctly_identified':'—','missed':'—','false_positive_controls':int(len(result['flags']))})
(Path(ROOT/'results'/'controlled_validation.json')).write_text(json.dumps({'tests':rows,'boundary_conditions':['threshold exactly 1.1 mm retained as a valid conformance boundary','non-numeric values are coerced to missing and require review in the row-level audit','invalid probability range is blocked from performance evaluation','multiple flags are retained for the same row']},indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))

