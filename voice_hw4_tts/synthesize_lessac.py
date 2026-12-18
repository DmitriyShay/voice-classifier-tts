from pathlib import Path
import wave
import pandas as pd,numpy as np,soundfile as sf
from scipy.signal import resample_poly
from pocketsphinx import Decoder
from piper import PiperVoice
import argparse
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--model',required=True);args=p.parse_args();voice=PiperVoice.load(args.model);dec=Decoder(samprate=16000,loglevel='ERROR');out=R/'data/tts_lessac';out.mkdir(exist_ok=True);rows=pd.read_csv(R/'data/tts_lessac_asr.csv').fillna('').to_dict('records') if (R/'data/tts_lessac_asr.csv').exists() else []
for r in pd.read_csv(R/'data/manifest.csv').query("split == 'train'").itertuples():
 if any(x['id']==r.id for x in rows): continue
 tmp=out/f'{r.id}.wav'
 with wave.open(str(tmp),'wb') as f: voice.synthesize_wav(r.text,f)
 x,sr=sf.read(tmp);from math import gcd
 g=__import__('math').gcd(sr,16000);y=resample_poly(x,16000//g,sr//g);path=tmp.with_suffix('.flac');sf.write(path,y,16000,subtype='PCM_16');tmp.unlink()
 dec.start_utt();dec.process_raw((np.clip(y,-1,1)*32767).astype('<i2').tobytes(),False,True);dec.end_utt();h=dec.hyp();rows.append({'id':r.id,'label':r.label,'asr':h.hypstr if h else '','audio':str(path.relative_to(R))});pd.DataFrame(rows).to_csv(R/'data/tts_lessac_asr.csv',index=False)
 print(r.id,len(rows),flush=True)
