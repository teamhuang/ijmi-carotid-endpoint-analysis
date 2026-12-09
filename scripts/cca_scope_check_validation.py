"""Small deterministic validation for the optional CCA scope audit."""
import json, tempfile
from pathlib import Path
import pandas as pd
from endpoint_quality_audit import audit

def main():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        d=pd.DataFrame([
            {'ID':'a','designated_imt':1.2,'segment_1':1.2,'segment_2':1.0,'segment_3':1.0,'segment_4':1.0,'segment_5':1.0,'segment_6':1.0,'cca_left_max_imt':1.2,'cca_right_max_imt':1.0,'prediction_probability':.5},
            {'ID':'b','designated_imt':.8,'segment_1':1.3,'segment_2':1.0,'segment_3':1.0,'segment_4':1.0,'segment_5':1.0,'segment_6':1.0,'cca_left_max_imt':1.1,'cca_right_max_imt':1.0,'prediction_probability':.5},
            {'ID':'c','designated_imt':.8,'segment_1':1.0,'segment_2':1.0,'segment_3':1.0,'segment_4':1.0,'segment_5':1.0,'segment_6':1.0,'cca_left_max_imt':None,'cca_right_max_imt':None,'prediction_probability':.5},
        ])
        cfg={'threshold_mm':1.1,'designated_field':'designated_imt','segment_fields':[f'segment_{i}' for i in range(1,7)],'cca_fields':['cca_left_max_imt','cca_right_max_imt'],'prediction_field':'prediction_probability','extreme_value_review_mm':4.0}
        d.to_csv(root/'input.csv',index=False); (root/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
        out=audit(root/'input.csv',root/'config.json',root/'output.json')
        scope=out['dimensions']['anatomical_scope_harmonization']
        assert scope['available_rows']==2 and scope['scope_not_nested_n']==0 and scope['binary_discordant_n']==0
        print(json.dumps({'status':'pass','available_rows':scope['available_rows'],'binary_discordant_n':scope['binary_discordant_n'],'no_cca_measurements':out['flag_counts'].get('no_cca_measurements',0)}))

if __name__=='__main__': main()
