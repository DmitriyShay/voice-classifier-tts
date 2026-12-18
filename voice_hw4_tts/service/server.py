"""FastAPI: аудио -> ASR -> выбранный текстовый классификатор."""
from pathlib import Path
import os,tempfile,subprocess,json,secrets
import numpy as np,soundfile as sf,joblib,torch,imageio_ffmpeg
from fastapi import FastAPI,File,UploadFile,HTTPException,Header
from pocketsphinx import Decoder
from service.network import BiLSTM,encode
import asyncio

ROOT=Path(__file__).resolve().parent;ASSETS=ROOT/'assets';app=FastAPI(title='Voice priority classifier')
model=None;kind=None;vocab=None;tokenizer=None

def load_model():
 global model,kind,vocab,tokenizer
 selection=json.loads((ASSETS/'selection.json').read_text());kind=selection['winner']
 if kind=='TF-IDF + Logistic Regression':model=joblib.load(ASSETS/'classic.joblib')
 elif kind=='PyTorch BiLSTM':
  checkpoint=torch.load(ASSETS/'bilstm.pt',map_location='cpu',weights_only=True);vocab=checkpoint['vocab'];model=BiLSTM(len(vocab));model.load_state_dict(checkpoint['state_dict']);model.eval()
 elif kind=='BERT-tiny':
  from transformers import AutoTokenizer,AutoModelForSequenceClassification
  tokenizer=AutoTokenizer.from_pretrained(ASSETS/'bert',local_files_only=True);model=AutoModelForSequenceClassification.from_pretrained(ASSETS/'bert',local_files_only=True);model.eval()
 else:raise ValueError('Unknown model selection')

def predict_text(text):
 if kind=='TF-IDF + Logistic Regression':return float(model.predict_proba([text])[0,1])
 with torch.no_grad():
  if kind=='PyTorch BiLSTM':logits=model(encode([text],vocab))
  else:logits=model(**tokenizer([text],return_tensors='pt',truncation=True,padding='max_length',max_length=128)).logits
  return float(torch.softmax(logits,dim=1)[0,1])

def process_bytes(raw):
 with tempfile.TemporaryDirectory() as directory:
  src=Path(directory)/'voice';dst=Path(directory)/'voice.wav';src.write_bytes(raw)
  subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-v','error','-nostdin','-y','-i',str(src),'-ac','1','-ar','16000','-c:a','pcm_s16le',str(dst)],check=True,timeout=90)
  info=sf.info(dst)
  if info.duration>120:raise ValueError('Максимальная длительность 120 секунд')
  x,sr=sf.read(dst,dtype='int16');decoder=Decoder(samprate=16000,loglevel='ERROR');decoder.start_utt();decoder.process_raw(x.tobytes(),False,True);decoder.end_utt();hyp=decoder.hyp();text=hyp.hypstr if hyp else ''
  if not text:raise ValueError('Не удалось распознать речь')
  prob=predict_text(text);return {'transcript':text,'label':'urgent' if prob>=.5 else 'not_urgent','probability_urgent':prob,'model':kind}

@app.on_event('startup')
def startup():load_model()

@app.get('/health')
def health():return {'status':'ok','model':kind}

@app.post('/predict')
async def predict(file:UploadFile=File(...),x_api_key:str=Header(default='')):
 expected=os.getenv('VOICE_API_KEY','')
 if expected and not secrets.compare_digest(expected,x_api_key):raise HTTPException(401,'Unauthorized')
 data=await file.read(20_000_001)
 if not data or len(data)>20_000_000:raise HTTPException(413,'Empty file or over 20 MB')
 try:return await asyncio.to_thread(process_bytes,data)
 except (ValueError,subprocess.CalledProcessError,subprocess.TimeoutExpired):raise HTTPException(422,'Не удалось обработать аудио')
