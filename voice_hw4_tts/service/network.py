import re,unicodedata
import torch
from torch import nn

def tokenize(s):
 s=unicodedata.normalize('NFKC',str(s)).lower().replace('’',"'")
 return re.findall(r"[a-z]+(?:'[a-z]+)?|\d+",s)

def encode(texts,vocab,max_len=128):
 result=[]
 for text in texts:
  ids=[vocab.get(t,1) for t in tokenize(text)][:max_len]
  ids=ids or [1]
  result.append(ids+[0]*(max_len-len(ids)))
 return torch.tensor(result,dtype=torch.long)

class BiLSTM(nn.Module):
 def __init__(self,vocab_size,embedding=64,hidden=48):
  super().__init__();self.emb=nn.Embedding(vocab_size,embedding,padding_idx=0);self.rnn=nn.LSTM(embedding,hidden,batch_first=True,bidirectional=True);self.dropout=nn.Dropout(.2);self.head=nn.Linear(hidden*2,2)
 def forward(self,x):
  lengths=(x!=0).sum(dim=1).clamp(min=1).cpu();seq=nn.utils.rnn.pack_padded_sequence(self.emb(x),lengths,batch_first=True,enforce_sorted=False);_,(h,_)=self.rnn(seq);return self.head(self.dropout(torch.cat((h[-2],h[-1]),dim=1)))
