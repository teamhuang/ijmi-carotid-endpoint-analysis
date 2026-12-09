
"""Configuration-driven endpoint quality audit for paired clinical fields."""
import argparse, json
from pathlib import Path
import pandas as pd
import numpy as np

def audit(input_csv, config_json, output_json):
    cfg=json.loads(Path(config_json).read_text(encoding='utf-8'))
    d=pd.read_csv(input_csv)
    seg=cfg['segment_fields']; des=cfg['designated_field']; th=float(cfg['threshold_mm'])
    required=[des]+seg
    missing=[c for c in required if c not in d.columns]
    if missing: raise ValueError('Missing required fields: '+', '.join(missing))
    ids='ID' if 'ID' in d.columns else ('id' if 'id' in d.columns else None)
    flags=[]
    if ids:
        dup=d[ids].duplicated(keep=False)
        for i in d.index[dup]: flags.append({'row':int(i),'type':'duplicate_patient_id','action':'review_duplicate_record'})
    for col in required:
        raw=d[col]
        converted=pd.to_numeric(raw,errors='coerce')
        bad=raw.notna() & converted.isna()
        for i in d.index[bad]: flags.append({'row':int(i),'type':'non_numeric_endpoint_value','field':col,'action':'review_or_recode_value'})
    d['_segment_count']=d[seg].notna().sum(axis=1)
    d['_segment_max']=d[seg].max(axis=1,skipna=True)
    for i in d.index[d['_segment_count'].eq(0)]: flags.append({'row':int(i),'type':'no_segment_measurements','action':'cannot_construct_segment_endpoint'})
    for i in d.index[d['_segment_count'].between(1,len(seg)-1)]: flags.append({'row':int(i),'type':'incomplete_segment_coverage','action':'report_coverage_and_review'})
    for col in [des,*seg]:
        vals=pd.to_numeric(d[col],errors='coerce')
        for i in d.index[vals.gt(float(cfg['extreme_value_review_mm']))]: flags.append({'row':int(i),'type':'extreme_imt_value','field':col,'action':'review_do_not_delete'})
    pred=cfg.get('prediction_field','prediction_probability')
    if pred not in d.columns:
        flags.append({'row':-1,'type':'missing_prediction_probability','action':'performance_evaluation_not_available'})
    else:
        p=pd.to_numeric(d[pred],errors='coerce')
        for i in d.index[p.isna() | p.lt(0) | p.gt(1)]: flags.append({'row':int(i),'type':'invalid_prediction_probability','action':'block_performance_evaluation'})
    des_y=pd.to_numeric(d[des],errors='coerce').ge(th)
    seg_y=d['_segment_max'].ge(th)
    discord=des_y.ne(seg_y) & d['_segment_count'].gt(0)
    non_estimable=[]
    des_available=des_y[d[des].notna()]
    if len(des_available) and (des_available.all() or (~des_available).all()):
        non_estimable.append('designated')
        flags.append({'row':-1,'type':'non_estimable_endpoint_metrics','endpoint':'designated','action':'block_AUC_BSS_and_calibration_intercept_for_all_positive_or_all_negative_labels'})
    seg_available=seg_y[d['_segment_count'].gt(0)]
    if len(seg_available) and (seg_available.all() or (~seg_available).all()):
        non_estimable.append('segment_derived')
        flags.append({'row':-1,'type':'non_estimable_endpoint_metrics','endpoint':'segment_derived','action':'block_AUC_BSS_and_calibration_intercept_for_all_positive_or_all_negative_labels'})
    for i in d.index[discord]: flags.append({'row':int(i),'type':'endpoint_discordance','action':'include_in_patient_level_difference_list'})
    cca_fields=cfg.get('cca_fields',[])
    cca_summary={'configured':bool(cca_fields)}
    if cca_fields:
        cca_missing=[c for c in cca_fields if c not in d.columns]
        cca_summary['fields']=cca_fields
        cca_summary['missing_fields']=cca_missing
        if not cca_missing:
            cca_count=d[cca_fields].notna().sum(axis=1)
            cca_max=d[cca_fields].max(axis=1,skipna=True)
            cca_y=cca_max.ge(th)
            nested=cca_max.le(d['_segment_max']) | cca_max.isna() | d['_segment_max'].isna()
            for i in d.index[cca_count.eq(0)]: flags.append({'row':int(i),'type':'no_cca_measurements','action':'cannot_construct_cca_scope_endpoint'})
            for i in d.index[~nested]: flags.append({'row':int(i),'type':'cca_scope_not_nested','action':'review_field_scope_or_measurement_definition'})
            cca_summary.update({'available_rows':int(cca_count.gt(0).sum()),'positive_n':int(cca_y[cca_count.gt(0)].sum()),'six_segment_positive_n':int(seg_y[cca_count.gt(0)].sum()),'scope_not_nested_n':int((~nested).sum()),'binary_discordant_n':int((cca_y.ne(seg_y)&cca_count.gt(0)).sum())})
    else:
        cca_summary['status']='not_configured'
    out={'n_rows':int(len(d)),'dimensions':{
        'provenance':{'status':cfg.get('provenance_status','unresolved')},
        'conformance':{'threshold_mm':th,'required_fields':required},
        'completeness':{'designated_available':int(d[des].notna().sum()),'segment_available':int(d['_segment_count'].gt(0).sum()),'segment_count_distribution':{str(k):int(v) for k,v in d['_segment_count'].value_counts().sort_index().items()}},
        'plausibility':{'extreme_value_review_mm':float(cfg['extreme_value_review_mm'])},
        'concordance':{'paired_n':int(d['_segment_count'].gt(0).sum()),'discordant_n':int(discord.sum()),'discordant_rate':float(discord[d['_segment_count'].gt(0)].mean())},
        'fitness_for_purpose':{'status':'blocked_non_estimable_endpoint_metrics' if non_estimable else 'requires paired model evaluation when predictions are supplied','non_estimable_endpoints':non_estimable},
        'anatomical_scope_harmonization':cca_summary},
        'flags':flags,'flag_counts':pd.Series([x['type'] for x in flags]).value_counts().to_dict() if flags else {}}
    Path(output_json).write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8'); return out
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--input',required=True); ap.add_argument('--config',required=True); ap.add_argument('--output',required=True); a=ap.parse_args(); audit(a.input,a.config,a.output)
