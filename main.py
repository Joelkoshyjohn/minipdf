
import pymupdf
import ollama
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Extract PDF text

doc = pymupdf.open("resume.pdf")
text = ""

for page in doc:
    text += page.get_text(sort=True) + "\n"

doc.close()

# 2. Create overlapping chunks

words = text.split()
chunks = []

chunk_size = 150
overlap = 30

for i in range(0, len(words), chunk_size - overlap):
    chunk = " ".join(words[i:i + chunk_size])
    chunks.append(chunk)

# 3. Create TF-IDF vectors

vectorizer = TfidfVectorizer(stop_words="english")
chunk_vectors = vectorizer.fit_transform(chunks)

# Store conversation history

history = []

# 4. Chatbot

while True:

    question = input("\nYou: ").strip()

    # Greeting for user

    if question.lower() in ["hi", "hai", "hello", "hey"]:
        print("Bot: Hello! Ask me anything about your PDF.")
        continue

    # Exit chatbot

    if question.lower() == "exit":
        break

    # Ignore empty questions

    if not question:
        continue

    # Use full text for short documents

    if len(words) <= 500:
        context = text

    else:
        question_vector = vectorizer.transform([question])

        scores = cosine_similarity(
            question_vector, chunk_vectors
        )[0]

        best_indices = scores.argsort()[-3:][::-1]

        context = "\n".join(
            chunks[i] for i in best_indices
        )

    # Debugging (optional)
    # print("\nRetrieved context:\n", context)

    # 5. Create prompt

    prompt = f"""
You are a PDF question answering assistant.

Rules:
- Answer only using the document.
- Include complete names.
- Include all relevant items when listing information.
- Do not guess or invent information.
- Understand minor spelling mistakes.
- If information is missing, say "Information not found".
- Give a short and direct answer.

Document:
{context}

Question:
{question}

Answer:
"""

    # 6. Prepare messages

    messages = [
        {
            "role": "system",
            "content": "You are a document question answering assistant. Never invent facts."
        }
    ] + history[-4:] + [
        {"role": "user", "content": prompt}
    ]

    # 7. Generate response

    response = ollama.chat(
        model="qwen2.5:1.5b",
        messages=messages,
        stream=True,
        keep_alive="30m",
        options={
            "temperature": 0.1,
            "num_predict": 150,
            "num_ctx": 2048
        }
    )

    answer = ""

    print("Bot: ", end="")

    for part in response:
        word = part["message"]["content"]
        print(word, end="", flush=True)
        answer += word

    print()

    # 8. Save conversation history

    history.append({
        "role": "user",
        "content": question
    })

    history.append({
        "role": "assistant",
        "content": answer
    })
