#!/usr/bin/env python
# coding: utf-8

# In[7]:


from datasets import load_dataset
import os
import datetime


# In[8]:


TARGET_SIZE = 2
TARGET_SIZE_BYTES = TARGET_SIZE * 1024 * 1024
MIN_ARTICLE_LEN = 20


# In[3]:


os.makedirs("data", exist_ok=True)

print("Connecting to Simple Wikipedia stream...")
dataset = load_dataset("wikimedia/wikipedia", "20231101.simple", split="train", streaming=True)


# In[4]:


collected_bytes = 0
articles = 0
TOPIC_KEYWORDS = [
    "artificial intelligence", "machine learning", "deep learning",
    "neural network", "chatgpt", "openai", "robotics", "computer vision",
    "natural language processing", "algorithm", "llm", "generative ai"
]
with open('data/dataset.txt', 'w',encoding='utf-8') as f:
    for data in dataset:
        text = data['text'].strip()
        title = data['title'].lower().strip()

        if len(text) < MIN_ARTICLE_LEN:
            continue

        elif any(keyword in title or keyword in text.lower() for keyword in TOPIC_KEYWORDS):
            f.write(text+"\n\n")

            collected_bytes += len(text.encode('utf-8'))

            articles += 1

        if collected_bytes >= TARGET_SIZE_BYTES:
            break


# In[5]:


articles,collected_bytes


# # dataset preparation

# In[5]:


import torch
from torch.utils.data import Dataset, DataLoader
import re
device = 'cuda' if torch.cuda.is_available() else 'cpu'
device


# In[9]:


class WikiTextDataset(Dataset):
    def __init__(self,data_path,seq_len=100):
        # Step 1: import the dataset
        self.seq_len = seq_len
        with open(data_path,'r',encoding='utf-8') as f:
            data = f.read()
            data = re.sub(r"[^a-zA-Z0-9\n\t\s.,!?]","",data)

            self.raw_data = data
        # Step 2: Build vocabulary from unique characters
        chars = sorted(list(set(data)))
        self.vacob_size = len(chars)
        self.char_to_idx = {char:idx for idx,char in enumerate(chars)}
        self.idx_to_char = {idx:char for idx,char in enumerate(chars)}

        # encoding entire text as number with idx
        self.data = [self.char_to_idx[char] for char in data]

    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        # take char 100 as input and extra adding shifting 1 to give target
        input_char = self.data[idx:idx+self.seq_len]
        target_char = self.data[idx+1:idx+self.seq_len+1]
        return torch.tensor(input_char,dtype=torch.long), torch.tensor(target_char,dtype=torch.long)


# In[10]:


dataset = WikiTextDataset('data/dataset.txt')
len(dataset)
dataset[0]


# In[11]:


dataloader = DataLoader(dataset,batch_size=128,shuffle=True)
input_batch, target_batch = next(iter(dataloader))
input_batch.shape, target_batch.shape
len(dataloader)


# In[12]:


input_batch[0],target_batch[0]


# # model building

# In[15]:


import torch.nn as nn


# In[16]:


class CharGenerator(nn.Module):
    def __init__(self, hidden_size, embedding_dim, num_layers, vacab_size):
        super(CharGenerator, self).__init__()
        self.embedding_layer = nn.Embedding(vacab_size,embedding_dim)

        self.lstm = nn.LSTM(embedding_dim,hidden_size,num_layers,batch_first=True)

        self.fc = nn.Linear(hidden_size,vacab_size)

    def forward(self,x,hidden=None):
        embed = self.embedding_layer(x)
        # print(embed.size())
        lstm_out, hidden = self.lstm(embed,hidden)
        # print(lstm_out.size())
        logits = self.fc(lstm_out)
        # print(logits.size())
        return logits,hidden


# In[24]:


model = CharGenerator(embedding_dim=128,hidden_size=64,num_layers=2,vacab_size=dataset.vacob_size).to(device)
# s = model(input_batch)


# # training

# In[40]:


loss_func = nn.CrossEntropyLoss()
optim = torch.optim.Adam(model.parameters(),lr=0.001)
loss_track = []


# In[41]:


from tqdm.auto import tqdm

EPOCHS = 4
for epoch in range(EPOCHS):
    batch_loss = 0
    batch_acc = 0
    for batch_no,(input_batch,target_batch) in enumerate(dataloader):
        input_batch = input_batch.to(device)
        target_batch = target_batch.to(device)

        optim.zero_grad()
        logits, hidden = model(input_batch)
        loss = loss_func(logits.view(-1,dataset.vacob_size),target_batch.view(-1))
        loss.backward()
        optim.step()

        if batch_no%500 == 0 or batch_no==0:
            print(f"{batch_no}\t{loss.item():.4f}")
        batch_loss += loss.item()

    if EPOCHS%2 == 0:
        torch.save(model.state_dict(),f'./models/{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}_checkpoint_{epoch}.pth')

    loss = batch_loss / len(dataloader)
    loss_track.append(loss)


# In[54]:





# In[27]:


INPUT_TEXT = 'alan'
SEQ_LEN = 100
TEMPERATURE = 0.8

check_point_weights = torch.load('models/20260709-192758_checkpoint_4.pth',map_location=device)

model.load_state_dict(check_point_weights)

input_seq = [dataset.char_to_idx[char] for char in INPUT_TEXT]
input_tensor = torch.tensor(input_seq,dtype=torch.long,device=device).unsqueeze(0)
generated = INPUT_TEXT

with torch.inference_mode():
    logits, hidden = loaded_model(input_tensor)
    last_logit = logits[:,-1,:]
    for _ in range(SEQ_LEN):
        prob = torch.softmax(last_logit/TEMPERATURE,dim=-1)
        pred_idx = torch.multinomial(prob,num_samples=1)
        idx_char = dataset.idx_to_char[pred_idx.item()]
        generated += idx_char

        # feed current pred hidden dim to next pred
        input_tensor = torch.tensor([[pred_idx]],dtype=torch.long,device=device).to(device)
        logits,hidden = model(input_tensor,hidden)
        last_logit = logits[:,-1,:]
        # print(dataset.idx_to_char[pred.item()],pred)
generated


# In[29]:


check_point_weights.keys()

