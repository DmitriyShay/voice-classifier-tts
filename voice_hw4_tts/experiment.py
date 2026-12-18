# %% IMPORTS
import os,random,copy,json,sys,subprocess
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd,torch,joblib
from torch import nn
from torch.utils.data import TensorDataset,DataLoader
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,f1_score,average_precision_score,roc_auc_score,confusion_matrix
from IPython.display import display
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from service.network import BiLSTM,tokenize,encode
os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['OMP_NUM_THREADS']='2'
random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.set_num_threads(2)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');print('Устройство:',device)
root=Path('.');out=root/'results';out.mkdir(exist_ok=True);assets=root/'service'/'assets';assets.mkdir(parents=True,exist_ok=True)
# %% DATA
m=pd.read_csv(root/'data/manifest.csv');assert set(m.label)=={'urgent','not_urgent'}
m['y']=(m.label=='urgent').astype(int)
# Нормализованные дубликаты не должны пересекать разбиения.
m['key']=m.text.map(lambda x:' '.join(tokenize(x)))
assert (m.groupby('key').split.nunique()<=1).all(), 'Утечка дубликатов!'
parts={k:m[m.split==k].copy().reset_index(drop=True) for k in ['train','validation','test']}
assert sum(map(len,parts.values()))==len(m)
print('Исходное число текстов по выборкам и классам:');display(pd.crosstab(m.split,m.label))
# Используются только ASR-транскрипции аудио, синтезированного по 24 train-текстам.
original_train=parts['train'].copy(); originals=set(original_train.id)
extra=[]
for voice in ['lessac','cori']:
 a=pd.read_csv(root/f'data/tts_{voice}_asr.csv').fillna('')
 assert len(a)==24 and not a.id.duplicated().any() and set(a.id)==originals
 assert not(set(a.id)&set(parts['validation'].id)) and not(set(a.id)&set(parts['test'].id))
 original_labels=original_train.set_index('id').label
 assert all(row.label==original_labels[row.id] for row in a.itertuples())
 assert (a.asr.str.strip()!='').all()
 a['text']=a.asr; a['y']=(a.label=='urgent').astype(int);a['source_id']=a.id;a['id']=a.id+'_'+voice
 extra.append(a)
parts['train']=pd.concat([original_train]+extra,ignore_index=True)
print('Обучение: 24 оригинала + 48 TTS/ASR; validation и test не изменены.')
print('Обучающих записей:',len(parts['train']))
# %% BASELINE
# TF-IDF с биграммами + логистическая регрессия, fit только на train.
classic=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,lowercase=True),LogisticRegression(C=2,max_iter=1000,random_state=42))
classic.fit(parts['train'].text,parts['train'].y)
def classic_prob(part):return classic.predict_proba(part.text)[:,1]
print('Классическая модель обучена.')
# %% BILSTM
# Словарь строится только на train; BiLSTM с обучаемым embedding и классификационной головой.
counts=Counter(t for text in parts['train'].text for t in tokenize(text));vocab={'<pad>':0,'<unk>':1}
for word in sorted(counts):vocab[word]=len(vocab)
net=BiLSTM(len(vocab)).to(device);optimizer=torch.optim.Adam(net.parameters(),lr=.003);lossfn=nn.CrossEntropyLoss()
X=encode(parts['train'].text,vocab);Y=torch.tensor(parts['train'].y.to_numpy(),dtype=torch.long)
loader=DataLoader(TensorDataset(X,Y),batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(42))
def lstm_prob(part):
 net.eval()
 with torch.no_grad():return torch.softmax(net(encode(part.text,vocab).to(device)),dim=1)[:,1].cpu().numpy()
def val_score(prob):
 y=parts['validation'].y.to_numpy();p=(prob>=.5).astype(int)
 return (f1_score(y,p,average='macro',zero_division=0),accuracy_score(y,p))
best=(-1.,-1.);best_state=None;best_epoch=0;patience=0
for epoch in range(1,31):
 net.train();losses=[]
 for x,y in loader:
  optimizer.zero_grad();loss=lossfn(net(x.to(device)),y.to(device));loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);optimizer.step();losses.append(loss.item())
 score=val_score(lstm_prob(parts['validation']));print(f'BiLSTM epoch={epoch} loss={np.mean(losses):.4f} val_macro_f1={score[0]:.4f} val_accuracy={score[1]:.4f}')
 if score>best:best=score;best_state=copy.deepcopy(net.state_dict());best_epoch=epoch;patience=0
 else:patience+=1
 if patience>=5:break
net.load_state_dict(best_state);lstm_epoch=best_epoch;print('BiLSTM, выбрана эпоха:',lstm_epoch)
# %% BERT
# BERT-tiny: дообучаются ВСЕ параметры эмбеддингов, 2 слоёв BERT, pooler и classification head.
# Конкретная revision фиксируется для воспроизводимости.
model_id='prajjwal1/bert-tiny';revision='6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837'
tokenizer=AutoTokenizer.from_pretrained(model_id,revision=revision)
bert=AutoModelForSequenceClassification.from_pretrained(model_id,revision=revision,num_labels=2).to(device)
print('Всего обучаемых параметров:',sum(p.numel() for p in bert.parameters() if p.requires_grad))
opt=torch.optim.AdamW(bert.parameters(),lr=2e-5,weight_decay=.01)
def bert_encoding(part):
 e=tokenizer(part.text.tolist(),truncation=True,padding='max_length',max_length=128,return_tensors='pt');return e
be=bert_encoding(parts['train']);ds=TensorDataset(be['input_ids'],be['attention_mask'],torch.tensor(parts['train'].y.to_numpy(),dtype=torch.long));bl=DataLoader(ds,batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(42))
def bert_prob(part):
 bert.eval();e=bert_encoding(part).to(device)
 with torch.no_grad():return torch.softmax(bert(**e).logits,dim=1)[:,1].cpu().numpy()
best=(-1.,-1.);best_state=None;best_epoch=0;patience=0
for epoch in range(1,11):
 bert.train();losses=[]
 for ids,mask,y in bl:
  opt.zero_grad();loss=bert(input_ids=ids.to(device),attention_mask=mask.to(device),labels=y.to(device)).loss;loss.backward();nn.utils.clip_grad_norm_(bert.parameters(),1);opt.step();losses.append(loss.item())
 score=val_score(bert_prob(parts['validation']));print(f'BERT epoch={epoch} loss={np.mean(losses):.4f} val_macro_f1={score[0]:.4f} val_accuracy={score[1]:.4f}')
 if score>best:best=score;best_state=copy.deepcopy(bert.state_dict());best_epoch=epoch;patience=0
 else:patience+=1
 if patience>=3:break
bert.load_state_dict(best_state);bert_epoch=best_epoch;print('BERT, выбрана эпоха:',bert_epoch)
# %% SELECT
# Выбор модели и эпох производится до анализа теста.
probs={'TF-IDF + Logistic Regression':classic_prob,'PyTorch BiLSTM':lstm_prob,'BERT-tiny':bert_prob}
validation=[]
for name,f in probs.items():
 f1,acc=val_score(f(parts['validation']));validation.append({'model':name,'val_macro_f1':f1,'val_accuracy':acc})
val=pd.DataFrame(validation);winner=val.sort_values(['val_macro_f1','val_accuracy'],ascending=False,kind='stable').iloc[0]['model'];print('Валидация и выбранная модель:');display(val);print('Модель для сервера:',winner)
# %% TEST
# Один общий отложенный test, PR-AUC = average precision для positive class urgent.
rows=[];errors=[];matrices={}
for name,f in probs.items():
 y=parts['test'].y.to_numpy();p=f(parts['test']);pred=(p>=.5).astype(int);cm=confusion_matrix(y,pred,labels=[0,1]);matrices[name]=cm.tolist()
 rows.append({'Модель':name,'Accuracy':accuracy_score(y,pred),'Macro-F1':f1_score(y,pred,average='macro',zero_division=0),'Weighted-F1':f1_score(y,pred,average='weighted',zero_division=0),'PR-AUC (urgent)':average_precision_score(y,p),'ROC-AUC':roc_auc_score(y,p)})
 print('\n',name,'— матрица (истинный × прогноз), порядок not_urgent, urgent:');display(pd.DataFrame(cm,index=['true not_urgent','true urgent'],columns=['pred not_urgent','pred urgent']))
 for i,r in parts['test'].iterrows():
  if int(pred[i])!=int(r.y):errors.append({'model':name,'id':r.id,'text':r.text,'true':r.label,'predicted':['not_urgent','urgent'][int(pred[i])],'score_urgent':float(p[i])})
table=pd.DataFrame(rows);display(table.round(4));err=pd.DataFrame(errors,columns=['model','id','text','true','predicted','score_urgent']);print('Ошибки test:');display(err)
table.to_csv(out/'comparison.csv',index=False);val.to_csv(out/'validation.csv',index=False);err.to_csv(out/'errors.csv',index=False);(out/'confusion_matrices.json').write_text(json.dumps(matrices,indent=2))
# %% EXPORT
# Для сервера сохраняются только разрешённые нами локальные артефакты.
joblib.dump(classic,assets/'classic.joblib')
torch.save({'state_dict':net.state_dict(),'vocab':vocab},assets/'bilstm.pt')
bert.save_pretrained(assets/'bert');tokenizer.save_pretrained(assets/'bert')
meta={'winner':winner,'bilstm_epoch':lstm_epoch,'bert_epoch':bert_epoch,'bert_base':model_id,'bert_revision':revision,'labels':{'0':'not_urgent','1':'urgent'}}
(assets/'selection.json').write_text(json.dumps(meta,indent=2));print('Артефакты:',assets,'; данные и метрики:',out)
