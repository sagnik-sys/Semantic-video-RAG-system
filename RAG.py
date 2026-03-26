import requests
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib

def create_embedding(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embedding = r.json()["embeddings"] 
    return embedding

def AI_model_response(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "deepseek-r1",
        "prompt": prompt,
        "stream": False
    })

    response = r.json()
    print(response)
    return response


df=joblib.load("embedding.joblib")
prompt=input("Enter Prompt: ") #Getting Prompts
plist=[]
plist.append(prompt)

prompt_embedding = create_embedding(plist)[0]

similarity = cosine_similarity(                 #Finding Cosine Similarity
    np.vstack(df['embedding']),
    [prompt_embedding]
)

similarity = similarity.flatten()

top = 10
max_indx = similarity.argsort()[::-1][:top]

print(max_indx)
new_df = df.loc[max_indx]
print(new_df[["title", "number", "text"]])

#You may write extra lines in the below prompt for better context
prompt = f'''Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}
---------------------------------
"{prompt}"
User asked this question related to the video chunks, you have to answer in a human way (dont mention the above format, its just for you) where and how much content is taught in which video (in which video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can only answer questions related to the course
'''
with open("prompt.txt", "w") as f:
    f.write(prompt)

response = AI_model_response(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)