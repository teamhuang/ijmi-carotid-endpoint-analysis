import json, tempfile
from pathlib import Path
import pandas as pd
from endpoint_quality_audit import audit
ROOT=Path(__file__).resolve().parents[1]; cfg=ROOT/'config'/'endpoint_definitions.json'
base={'ID':[1,2],'designated_imt':[1.1,1.0],'segment_1':[1.1,1.0],'segment_2':[1.0,1.0],'segment_3':[1.0,1.0],'segment_4':[1.0,1.0],'segment_5':[1.0,1.0],'segment_6':[1.0,1.0],'prediction_probability':[0,1]}
checks=[]
with tempfile.TemporaryDirectory() as td:
    td=Path(td)
    def run(name,data,config=None):
        inp=td/(name+'.csv'); out=td/(name+'.json'); data.to_csv(inp,index=False)
        return audit(inp,config or cfg,out)
    x=run('threshold',pd.DataFrame(base)); checks.append(['IMT exactly 1.1 mm',not any(f['type']=='non_numeric_endpoint_value' for f in x['flags'])])
    z=pd.DataFrame(base).astype(object); z.loc[0,'designated_imt']='bad'; z.loc[1,'segment_1']=''; x=run('nonnumeric',z); checks.append(['Non-numeric or empty values',x['flag_counts'].get('non_numeric_endpoint_value',0)>=1])
    x=run('valid_probability',pd.DataFrame(base)); checks.append(['Probability 0 or 1',x['flag_counts'].get('invalid_prediction_probability',0)==0])
    z=pd.DataFrame(base).astype(object); z.loc[0,'prediction_probability']=1.2; x=run('invalid_probability',z); checks.append(['Probability <0 or >1',x['flag_counts'].get('invalid_prediction_probability',0)>=1])
    z=pd.DataFrame(base).astype(object); z['designated_imt']=1.2; z['segment_1']=1.2; x=run('all_positive',z); checks.append(['All labels positive or negative',x['flag_counts'].get('non_estimable_endpoint_metrics',0)>=2 and x['dimensions']['fitness_for_purpose']['status']=='blocked_non_estimable_endpoint_metrics'])
    z=pd.DataFrame(base).astype(object); z.loc[0,'ID']=z.loc[1,'ID']; z.loc[0,'designated_imt']=5.2; z.loc[0,'prediction_probability']=1.2; x=run('multiple',z); checks.append(['Multiple simultaneous flags',len(x['flags'])>=3])
    z=pd.DataFrame(base); x1=run('order1',z); x2=run('order2',z.iloc[::-1].reset_index(drop=True)); checks.append(['Row-order permutation',x1['flag_counts']==x2['flag_counts']])
    z=z.rename(columns={'designated_imt':'d','segment_1':'s1','segment_2':'s2','segment_3':'s3','segment_4':'s4','segment_5':'s5','segment_6':'s6','prediction_probability':'p'})
    cfg2=td/'config.json'; cfg2.write_text(json.dumps({'threshold_mm':1.1,'designated_field':'d','segment_fields':['s1','s2','s3','s4','s5','s6'],'prediction_field':'p','extreme_value_review_mm':4.0}),encoding='utf-8')
    x=run('alternate_config',z,cfg2); checks.append(['Alternative field configuration',x['n_rows']==2])
(Path(ROOT/'results'/'boundary_validation.json')).write_text(json.dumps({'checks':[{'condition':a,'status':'Pass' if b else 'Fail'} for a,b in checks]},indent=2),encoding='utf-8')
print(checks)

