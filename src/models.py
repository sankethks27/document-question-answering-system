"""Quantized pretrained MiniLM and FLAN-T5 inference with ONNX Runtime."""
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from .settings import MODELS
def session(path):
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1
    opts.log_severity_level=3
    return ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
class Embedder:
    def __init__(self,root=MODELS/'embedding'):
        self.tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256);self.tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        self.model=session(root/'model_quint8_avx2.onnx')
    def encode(self,texts,batch_size=16):
        if not texts:return np.empty((0,384),np.float32)
        vectors=[]
        for i in range(0,len(texts),batch_size):
            toks=self.tokenizer.encode_batch(texts[i:i+batch_size])
            ids=np.array([t.ids for t in toks],dtype=np.int64)
            mask=np.array([t.attention_mask for t in toks],dtype=np.int64)
            types=np.array([t.type_ids for t in toks],dtype=np.int64)
            feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types}
            hidden=self.model.run(None,{x.name:feeds[x.name] for x in self.model.get_inputs()})[0]
            if hidden.ndim==3: pooled=(hidden*mask[:,:,None]).sum(1)/np.maximum(mask.sum(1,keepdims=True),1)
            elif hidden.ndim==2:pooled=hidden
            else:raise RuntimeError(f'Unexpected embeddings: {hidden.shape}')
            pooled=pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-9)
            vectors.append(pooled.astype(np.float32))
        return np.concatenate(vectors)
class Generator:
    def __init__(self,root=MODELS/'generator'):
        self.tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=512)
        self.encoder=session(root/'encoder_model_quantized.onnx')
        self.decoder=session(root/'decoder_model_quantized.onnx')
    def generate(self,prompt,max_new_tokens=48):
        tok=self.tokenizer.encode(prompt);ids=np.array([tok.ids],dtype=np.int64);mask=np.ones_like(ids)
        encfeeds={'input_ids':ids,'attention_mask':mask}
        hidden=self.encoder.run(None,{x.name:encfeeds[x.name] for x in self.encoder.get_inputs()})[0]
        output=[0] # T5 decoder starts with PAD, EOS is 1
        for _ in range(max_new_tokens):
            feeds={'input_ids':np.array([output],dtype=np.int64),'encoder_hidden_states':hidden,'encoder_attention_mask':mask,'attention_mask':mask,'decoder_input_ids':np.array([output],dtype=np.int64)}
            logits=self.decoder.run(['logits'],{x.name:feeds[x.name] for x in self.decoder.get_inputs()})[0]
            token=int(np.argmax(logits[0,-1]));output.append(token)
            if token==1: break
        return self.tokenizer.decode(output,skip_special_tokens=True).strip()

class Reader:
    """DistilBERT SQuAD extractive QA. Model scores rank spans, not correctness probabilities."""
    def __init__(self,root=MODELS/'reader'):
        self.tokenizer=Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=384,strategy='only_second')
        self.tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        self.model=session(root/'model_quantized.onnx')
    def read(self,question,hits,max_tokens=28):
        if not hits:return None
        enc=self.tokenizer.encode_batch([(question[:400],x['text']) for x in hits])
        ids=np.asarray([t.ids for t in enc],dtype=np.int64)
        mask=np.asarray([t.attention_mask for t in enc],dtype=np.int64)
        types=np.asarray([t.type_ids for t in enc],dtype=np.int64)
        feeds={'input_ids':ids,'attention_mask':mask,'token_type_ids':types}
        starts,ends=self.model.run(['start_logits','end_logits'],{x.name:feeds[x.name] for x in self.model.get_inputs()})
        from scipy.special import logsumexp
        candidates=[]
        for i,(hit,tok) in enumerate(zip(hits,enc)):
            valid=[j for j,seq in enumerate(tok.sequence_ids) if seq==1 and tok.attention_mask[j] and tok.offsets[j][1]>tok.offsets[j][0]]
            if not valid:continue
            sp=starts[i]-logsumexp(starts[i,valid]);ep=ends[i]-logsumexp(ends[i,valid])
            for lo in sorted(valid,key=lambda j:sp[j],reverse=True)[:12]:
                for hi in sorted(valid,key=lambda j:ep[j],reverse=True)[:12]:
                    if lo<=hi<lo+max_tokens:
                        a,b=tok.offsets[lo][0],tok.offsets[hi][1]
                        span=hit['text'][a:b].strip()
                        if not any(c.isalnum() for c in span):continue
                        score=float(sp[lo]+ep[hi]-.25*i)
                        candidates.append((score,span,hit))
        if not candidates:return None
        score,span,hit=max(candidates,key=lambda x:x[0])
        return dict(answer=span,score=score,hit=hit)
