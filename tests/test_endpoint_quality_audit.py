
import json, subprocess, sys
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
d=pd.DataFrame({'ID':[1,1,2,3,4,5],'designated_imt':[1.2,1.0,5.2,1.0,1.3,1.0],'segment_1':[1.1,None,0.8,1.2,None,0.9],'segment_2':[None,None,None,None,None,1.2],'segment_3':[None,None,None,None,None,None],'segment_4':[None,None,None,None,None,None],'segment_5':[None,None,None,None,None,None],'segment_6':[None,None,None,None,None,None],'prediction_probability':[.2,.3,1.2,.4,.5,.6]})
inp=root/'tests'/'synthetic_endpoint_data.csv'; out=root/'tests'/'synthetic_audit.json'; d.to_csv(inp,index=False)
subprocess.run([sys.executable,str(root/'scripts'/'endpoint_quality_audit.py'),'--input',str(inp),'--config',str(root/'config'/'endpoint_definitions.json'),'--output',str(out)],check=True)
x=json.loads(out.read_text(encoding='utf-8')); types=set(y['type'] for y in x['flags'])
expected={'duplicate_patient_id','no_segment_measurements','incomplete_segment_coverage','extreme_imt_value','invalid_prediction_probability','endpoint_discordance'}
assert expected <= types, (expected,types)
print('synthetic audit tests passed')
