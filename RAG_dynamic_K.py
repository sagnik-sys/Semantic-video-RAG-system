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


def dynamic_k(similarity, min_k=3, max_k=10, relative_threshold=0.85):
    """
    Select chunks whose similarity is within a percentage
    of the best matching chunk.
    """

    # Sort similarities in descending order
    sorted_idx = similarity.argsort()[::-1]
    sorted_scores = similarity[sorted_idx]

    # Compute the dynamic similarity cutoff
    best_score = sorted_scores[0]
    cutoff = best_score * relative_threshold

    selected = []

    for idx, score in zip(sorted_idx, sorted_scores):

        # Always retrieve at least min_k chunks
        if len(selected) < min_k:
            selected.append(idx)

        # Retrieve more chunks while they satisfy the cutoff
        elif score >= cutoff and len(selected) < max_k:
            selected.append(idx)

        # Remaining scores are below the cutoff
        else:
            break

    return np.array(selected)


# Load embeddings
df = joblib.load("embedding.joblib")

# Get user query
prompt = input("Enter Prompt: ")

prompt_embedding = create_embedding([prompt])[0]

# Compute cosine similarity
similarity = cosine_similarity(
    np.vstack(df["embedding"]),
    [prompt_embedding]
).flatten()

# Dynamic-K retrieval
max_indx = dynamic_k(
    similarity,
    min_k=3,
    max_k=10,
    relative_threshold=0.85
)

print("Retrieved Chunks:", len(max_indx))
print(max_indx)

new_df = df.loc[max_indx]

print(new_df[["title", "number", "text"]])

# Build prompt for the LLM
prompt = f'''Here are video subtitle chunks containing video title, video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")}

---------------------------------
"{prompt}"

User asked this question related to the video chunks. Answer naturally without mentioning the chunk format. Mention:
- Which video(s) contain the answer.
- Relevant timestamps.
- Explain the concept clearly.
- Guide the user to the most relevant video.

If the question is unrelated to the course, reply that you can only answer questions related to the course.
'''

with open("prompt.txt", "w") as f:
    f.write(prompt)

response = AI_model_response(prompt)["response"]

print(response)

with open("response.txt", "w") as f:
    f.write(response)