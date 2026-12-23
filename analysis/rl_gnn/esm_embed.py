"""Mean-pooled ESM-2 (35M) embeddings for cascade proteins -> data/uniprot/esm2_35m.pt {accession: [480]}."""
import json, time, torch
from transformers import AutoTokenizer, AutoModel
torch.set_num_threads(2)
seqs = {k: v for k, v in json.load(open("data/uniprot/cascade_sequences.json")).items() if v}
name = "facebook/esm2_t12_35M_UR50D"
tok = AutoTokenizer.from_pretrained(name); model = AutoModel.from_pretrained(name).eval()
out, t = {}, time.time()
items = sorted(seqs.items(), key=lambda kv: len(kv[1]))
B = 8
with torch.no_grad():
    for i in range(0, len(items), B):
        batch = items[i:i + B]
        enc = tok([s[:1022] for _, s in batch], return_tensors="pt", padding=True)
        h = model(**enc).last_hidden_state
        m = enc["attention_mask"].clone(); m[:, 0] = 0
        m[torch.arange(len(batch)), enc["attention_mask"].sum(1) - 1] = 0      # drop cls / eos
        e = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        for (k, _), v in zip(batch, e):
            out[k] = v.clone()
        if i % 800 == 0:
            print(i, len(items), round(time.time() - t), flush=True)
torch.save(out, "data/uniprot/esm2_35m.pt")
print("done", len(out), time.time() - t)
