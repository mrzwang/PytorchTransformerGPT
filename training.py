import torch
import torch.nn as nn
from torch.nn import functional as F
import mmap
import random
import pickle
import argparse

parser = argparse.ArgumentParser(description="")

parser.add_argument('-batch_size', type=str, required=True, help='Provide a batch size')
parser.add_argument('-block_size', type=str, required=True, help='Provide a block size')
parser.add_argument('-max_iters', type=str, required=True, help='Provide number of training iterations')

args = parser.parse_args()
device = 'xpu' if torch.xpu.is_available() else 'cpu'
print(device)

block_size = args.block_size # formerly 16
batch_size = args.batch_size  # formerly 32
max_iters = args.max_iters # formerly 1000
learning_rate = 3e-4
eval_iters = 100
eval_interval = 500
n_embd = 384
n_head = 1
n_layer = 1
dropout = 0.2


chars = ""

with open('./processed/vocab.txt', 'r', encoding='utf-8') as f:
    text = f.read()
    chars = sorted(list(set(text)))
    
vocab_size = len(chars)

# Get files with memory mapping in case we have a larger dataset
   
def get_random_chunk(split):
    filename = "./processed/output_train.txt" if split == 'train' else "./processed/output_val.txt"
    with open(filename, 'rb') as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            file_size = len(mm)
            start_pos = random.randint(0, (file_size) - block_size*batch_size)
            
            mm.seek(start_pos)
            block = mm.read(block_size * batch_size-1)
            
            decoded_block = block.decode('utf-8', errors='ignore').replace('\r', '')
            data = torch.tensor(encode(decoded_block), dtype=torch.long)
    
    return data
        
# Create Encoder and Decoder Character Level

string_to_int = {ch : i for i,ch in enumerate(chars)}
int_to_string = {i : ch for i,ch in enumerate(chars)}
encode = lambda s: [string_to_int[c] for c in s]
decode = lambda l: ''.join([int_to_string[i] for i in l])


def get_batch(split):
    data = get_random_chunk(split)
    ix = torch.randint(len(data) - block_size, (batch_size,))
    #print(ix)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
        
    model.train()
    return out


class Head(nn.Module): # This is scaled dot product attention aka one head of self-attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        
        # Register mask state so we dont have to recreate our mask each time
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        
        # k.shape[-1] ** -0.5 scales by 1/sqrt(length of a row in the keys)
        # dot product of k and q
        wei = q @ k.transpose(-2, -1) * k.shape[-1] ** (-0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-1e10'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        
        v = self.value(x)
        out = wei @ v

        return out
            
class MultiHeadAttention(nn.Module): # Implements multihead attention (multiple heads of self-attention in parallel)
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # Recall shape is (B, T, C), concatenate along feature dimension (C)
        out = torch.cat([h(x) for h in self.heads], dim=-1) #(B, T, [h1, h1, h1, h1, h2, h2, h2, h2, . . .])
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module): # Feed Forward Network
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)

class Block(nn.Module): # Decoder Block with Residual Connections
    def __init__(self, n_embd, n_head):
        super().__init__()
                
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd) 
        self.ln2 = nn.LayerNorm(n_embd)
        
    def forward(self, x):
        y = self.sa(x) # Self attention
        x = self.ln1(x + y) # Residual Connection
        y = self.ffwd(x) # Feed Forward
        x = self.ln2(x + y) # 2nd Connection
        return x
    
class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        # Create n_layer encoder decoder layers
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        
        # End of network layer norm to help the model converge after decoder computation
        self.ln_f = nn.LayerNorm(n_embd)
        
        # Final transformation for our softmax function
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        
    def forward(self, index, targets=None): 
        B, T = index.shape
       
        tok_emb = self.token_embedding_table(index)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device))
        x = tok_emb + pos_emb # Feed the combined signal into
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        
        if targets is None:
            loss = None
        else:
        # B: Batch, T: Time (sequence of integers (input)), C: Channels (vocabular size) 
        # Aka: B -> number of words we want
        # T -> Block_size
        # C: Each char has a vector embedding, C is the size of that emb
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
    '''
    def generate(self, index, max_new_tokens):
        # recall index is (B, T) array of indices in current context
        for _ in range(max_new_tokens):
            # get preds
            # We can do better here by just passing the last element of index
            logits, loss = self.forward(index) 
            logits = logits[:, -1, :] #last time step (B, C)
            probs = F.softmax(logits, dim=-1)
            index_next = torch.multinomial(probs, num_samples=1)
            index = torch.cat((index, index_next), dim=1)
            
        return index
    '''

    def generate(self, index, max_new_tokens):
        # recall index is (B, T) array of indices in current context
        for _ in range(max_new_tokens):
            # get preds
            logits, loss = self.forward(index) 
            logits = logits[:, -1, :] # last time step (B, C)
            
            # Add numerical stability: replace any NaN/Inf values with zeros
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logits = torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0)
            
            # Apply temperature scaling for additional stability
            temperature = 1.0  # You can adjust this (lower = more conservative)
            logits = logits / temperature
            
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Safety check: ensure valid probability distribution
            if torch.isnan(probs).any() or torch.isinf(probs).any() or (probs < 0).any():
                # Replace with uniform distribution if invalid
                probs = torch.ones_like(probs) / probs.size(-1)
            
            # Sample next token
            index_next = torch.multinomial(probs, num_samples=1)
            index = torch.cat((index, index_next), dim=1)
            
        return index    
        
model = GPTLanguageModel(vocab_size)
# print('loading model prameters. . .')
# with open('./models/model-01.pkl', 'rb') as f:
#     model = pickle.load(f)
# print('loaded successfully')
m = model.to(device)

# Train the bigram model
#learning_rate = 3e-4
#max_iters = 10000
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for iter in range(max_iters):
    if iter % eval_iters == 0:
        losses = estimate_loss()
        print(f'step: {iter}, loss: {losses["train"]:.4f}, val loss: {losses["val"]:.4f}')
    # get x and y
    xb, yb = get_batch('train')
    
    # eval
    logits, loss = model.forward(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    
print(loss.item())

with open('./models/model-01.pkl', 'wb') as f:
    pickle.dump(model, f)
print('Model Saved!')