from pathlib import Path
import csv,hashlib,json,statistics
root=Path(__file__).resolve().parent
d=json.loads((root/'input/report.json').read_bytes())
raw=(root/'input/manifest.json').read_bytes().replace(b'\r\n',b'\n')
assert d['input_sha256']['manifest'] in {hashlib.sha256(v).hexdigest() for v in (raw,raw.replace(b'\n',b'\r\n'))}
duration={a['video_id']:a['duration_s'] for a in json.loads(raw)['videos'] if a['split']=='dev'}
def read(k):
    rows=d[k]['per_query']
    assert len(rows)==60 and all(a['split']=='dev' for a in rows)
    return {a['query_id']:a for a in rows}
q=read('keyframe')
t=read('temporal')
assert len(q)==60 and q.keys()==t.keys()
def window(c,w,D):
    length=min(w,D)
    start=max(0,min(c-length/2,D-length))
    return [round(start,6),round(start+length,6)]
def iou(x,y):
    a,b=x
    c,e=y
    return max(0,min(b,e)-max(a,c))/(max(b,e)-min(a,c))
assert window(1,5,12)==[0,5] and window(11,5,12)==[7,12] and window(2,5,3)==[0,3]
rows=[]
for key,r in q.items():
    video=r['video_id']
    assert t[key]['video_id']==video
    D=duration[video]
    gt=r['time_windows']
    centers=[a['timestamp'] for a in sorted(r['predictions'],key=lambda a:a['rank'])[:5]]
    baseline=[[a['t_start'],a['t_end']] for a in sorted(t[key]['predictions'],key=lambda a:a['rank'])[:5]]
    assert all(0<=a<b<=D+1e-6 for a,b in baseline+gt)
    predictions={f'Fixed {w}s':[window(c,w,D) for c in centers] for w in (3,5,10)}
    predictions['Rewind']=baseline
    m=min(len(centers),len(baseline))
    for method,p in predictions.items():
        scores=[max(iou(x,y) for y in gt) for x in p]
        top=scores[0] if scores else 0
        hit=int(max(scores,default=0)>=0.5)
        if method=='Rewind':
            assert abs(t[key]['miou']-top)<1e-6 and hit==t[key]['r@5_tiou_0.5']
        rows.append(dict(query_id=key,video=video,query=r['query'],method=method,GT=gt,intervals=p,
                         tIoU=scores,n=len(p),R1=int(top>=.5),R5=hit,IoU1=top,matched_k=m,
                         matched_hit=int(max(scores[:m],default=0)>=.5)))
summary=[]
for name in predictions:
    rr=[a for a in rows if a['method']==name]
    def count(k):return sum(a[k] for a in rr)
    summary.append(dict(method=name,N=len(rr),windows=count('n'),hits1=count('R1'),hits5=count('R5'),
                        R1=count('R1')/60,R5=count('R5')/60,mIoU=statistics.mean(a['IoU1'] for a in rr),
                        matched_windows=count('matched_k'),matched_hits=count('matched_hit')))
for name,records in [('summary',summary),('per_query',rows)]:
    with (root/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=records[0]);out.writeheader();out.writerows(records)
(root/'results.json').write_text(json.dumps(dict(summary=summary,details=rows),ensure_ascii=False,indent=2),encoding='utf-8')
for a in summary:print(a)
