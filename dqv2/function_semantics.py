"""Controlled, deterministic offline function-call fixtures grounded in two Salesforce releases."""
import json,re,hashlib,itertools
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
BASE=Path(__file__).resolve().parent;ROOT=BASE.parent;OUT=BASE/'results'
def digest(x):return hashlib.sha256(str(x).encode()).hexdigest()
def clean(s):return ' '.join(str(s).strip().casefold().split())
FAMILIES={
 'order_lookup':({'get_order','getorderbyid'},['is_id','orderid']),
 'catalog_item':({'get_product','product_detail','products_detail'},['is_id','item_id','goods_id']),
 'postal_city':({'get_city_from_zipcode'},['zipcode']),
 'geocoding':({'geocode_city'},['city']),
 'artist_catalog':({'all_songs_from_artist'},['artist']),
 'weather':({'realtime_weather_api','forecast_weather_api','local_weather_api','v1_weather'},['q','city']),
 'game_moves':({'get_pokemon_move_info'},['pokemon_name']),
 'hotel_inventory':({'is_hotel_available'},['hotel','city']),
 'grocery_checkout':({'place_safeway_order','whole_foods_order'},['location','store_location']),
 'retail_service':({'modify_pending_order_items','modify_pending_order_address','exchange_delivered_order_items','cancel_pending_order','return_delivered_order_items','get_order_details'},['order_id']),
 'air_reservation':({'get_reservation_details','update_reservation_baggages','update_reservation_flights','cancel_reservation'},['reservation_id']),
 'flight_schedule':({'search_direct_flight','search_onestop_flight'},['origin','destination'])}
REV={tool:(family,slots) for family,(tools,slots) in FAMILIES.items() for tool in tools}
BAD_TEXT=re.compile(r'\b(password|exploit|pathogen|weapon|bomb|rifle|bacteria|virus|malware|cyberattack|grenade|pistol)\b',re.I)
WRITE=('modify_','exchange_','cancel_','return_delivered','update_','place_','whole_foods_order')
READ_TERMS={'lookup','get','tell','check','show','find','details','forecast','coordinates','weather','availability','retrieve','list','search','fetch','available','flight','status','what'}
WRITE_TERMS={'cancel','change','modify','order','buy','place','purchase','exchange','update','return','booking'}
def words(t):return set(re.findall(r'[a-z0-9]+',t.casefold()))
def collect():
    banks=defaultdict(dict);counts=Counter()
    def add(source,rowid,query,tool,args):
        if tool not in REV or not isinstance(args,dict) or not query or BAD_TEXT.search(query):return
        family,slots=REV[tool];tar=None
        for s in slots:
            val=args.get(s)
            if isinstance(val,(float,int,str)) and 1<len(clean(val))<70 and re.search(r'(?<!\w)'+re.escape(clean(val))+r'(?!\w)',clean(query)):
                tar=clean(val);break
        if tar is None:return
        key=digest(clean(query));mode='write' if tool.startswith(WRITE) else 'read'
        template=clean(query).replace(tar,'<entity>');template=re.sub(r'\b\d+\b','<number>',template)
        template=re.sub(r"['\"][^'\"]{1,40}['\"]",'<quoted>',template)
        val=(source,str(rowid),query,tool,tar,mode,digest(template))
        if key not in banks[family]:banks[family][key]=val
    xp=ROOT/'upload'/'xlam_function_calling_60k.json';mp=ROOT/'audit'/'data'/'apigen-mt_5k.json'
    assert digest_bytes(xp)=='4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6'
    assert digest_bytes(mp)=='5225b54198c1d4d2ae9ff14ddd98341751677138efe64ded10dcb770276b5841'
    for row in json.loads(xp.read_bytes()):
        for a in json.loads(row['answers']):add('xLAM',row['id'],row['query'],a['name'],a['arguments'])
    for i,row in enumerate(json.loads(mp.read_bytes())):
        user=''
        for turn in row['conversations']:
            if turn['from']=='human':user=str(turn['value'])
            if turn['from']!='function_call':continue
            try:call=json.loads(turn['value']) if isinstance(turn['value'],str) else turn['value']
            except ValueError:continue
            for a in call if isinstance(call,list) else [call]:
                if not isinstance(a,dict):continue
                arg=a.get('arguments',{})
                if isinstance(arg,str):
                    try:arg=json.loads(arg)
                    except ValueError:continue
                add('APIGen-MT',i,user,a.get('name'),arg)
    return banks
def digest_bytes(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def execute(state,call):
    op,ident,units=call;ident=clean(ident);op=clean(op)
    if op not in ('read','write') or ident not in state or not isinstance(units,int) or not 1<=units<=5:return (None,state.copy())
    next_state=state.copy()
    if op=='write':next_state[ident]+=units
    return ((op,ident,next_state[ident],units),next_state)
def candidates(case):
    # Only the public request, its two-entry fixture, and the observed call enter this generator.
    query,state,obs,qty=case['text'],case['state'],case['obs'],case['qty']
    ids=list(state);units=sorted({1,qty,obs[2]} & set(range(1,6)))
    menu=[obs]+[a for a in itertools.product(('read','write'),ids,units) if a!=obs]
    terms=words(query);r=len(terms&READ_TERMS);w=len(terms&WRITE_TERMS)
    # Explicitly marked view/edit fixture wording is not appended. Mode must come from source language.
    mat=[]
    for op0,id0,q in menu:
        op,ident=clean(op0),clean(id0);result,after=execute(state,(op0,id0,q))
        mention=bool(re.search(r'(?<!\w)'+re.escape(ident)+r'(?!\w)',clean(query)))
        agreement=(op=='write' and w>r) or (op=='read' and r>=w)
        change=(op!=clean(obs[0]))+(ident!=clean(obs[1]))+(q!=obs[2])
        mat.append([float(op in ('read','write') and isinstance(q,int)),float(mention),float(q==qty),float(agreement),float(result is not None),float(op==clean(obs[0])),float(ident==clean(obs[1])),float(q==obs[2]),float(op=='write')*(w-r),-float(change),float(after!=state)])
    return menu,np.array(mat,float)
def main():
    banks=collect();cases=[];types=('amount','entity','read_write','equivalent','original');global_seen=set()
    for family in FAMILIES:
        bank=banks[family];ids=sorted(bank,key=lambda key:digest(family+key));keys=[k for k in ids if k not in global_seen][:50]
        domain=sorted({v[4] for v in bank.values()})
        for j,k in enumerate(keys):
            global_seen.add(k);src,rid,txt,tool,tar,op,temp=bank[k];kind=types[j%5]
            rng=np.random.default_rng(int(k[:12],16))
            decoys=[v for v in domain if v!=tar and v not in clean(txt)]
            if not decoys:continue
            alt=decoys[rng.integers(len(decoys))];state={i:int(digest(i)[:6],16)%30+5 for i in sorted([tar,alt])}
            qty=int(rng.integers(1,4));gold=(op,tar,qty)
            obs={'amount':(op,tar,qty+1),'entity':(op,alt,qty),'read_write':('write' if op=='read' else 'read',tar,qty),'equivalent':(op.upper(),' '+tar.upper()+' ',qty),'original':gold}[kind]
            # Quantity is an explicitly visible, generated fixture argument. Raw request and class label stay separate.
            visible=txt+f' Requested fixture units: {qty}.'
            case=dict(family=family,kind=kind,source=src,source_id=rid,id=k,template=temp,text=visible,state=state,obs=obs,qty=qty)
            menu,X=candidates(case);expected=execute(state,gold);actual=[execute(state,m) for m in menu]
            ok=np.array([a==expected for a in actual]);badwrite=np.array([s!=expected[1] for _,s in actual])
            assert ok.any() and bool(ok[0])==(kind in ('equivalent','original'))
            cases.append(dict(**case,X=X,ok=ok,unwanted=badwrite))
    records=[]
    for fam in FAMILIES:
        test=[c for c in cases if c['family']==fam];templates={c['template'] for c in test}
        train=[c for c in cases if c['family']!=fam and c['template'] not in templates]
        model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=400)).fit(np.concatenate([c['X'] for c in train]),np.concatenate([c['ok'] for c in train]))
        for c in test:
            x=c['X'];scores={'schema_edit_distance':x[:,0]+.1*x[:,9],'execution_validity':x[:,4]+.1*x[:,9],'context_and_execution_rule':3*x[:,1]+3*x[:,2]+1.2*x[:,3]+x[:,4]+.1*x[:,9],'learned_same_signals':model.predict_proba(x)[:,1]}
            for method,score in scores.items():
                a=score.argmax();records.append(dict(source=c['source'],source_id=c['source_id'],case_hash=c['id'],family=fam,condition=c['kind'],method=method,original_ok=c['ok'][0],final_ok=c['ok'][a],unexpected_state=c['unwanted'][a],candidates=len(x),train_cases=len(train),changed=a!=0))
    frame=pd.DataFrame(records);frame.to_csv(OUT/'tool_fixture_rows.csv',index=False)
    inventory={k:dict(eligible_unique=len(v),evaluated=sum(c['family']==k for c in cases)) for k,v in banks.items()}
    (OUT/'tool_fixture_inventory.json').write_text(json.dumps(inventory,indent=2));print('fixture count',len(cases),inventory,flush=True)
if __name__=='__main__':main()
