from transformers import pipeline
import re

# Load models (PEGASUS as required)
summarizer = pipeline(
    "summarization",
    model="google/pegasus-xsum",
    device=-1   # CPU
)

translator = pipeline(
    "translation_en_to_hi",
    model="Helsinki-NLP/opus-mt-en-hi",
    device=-1
)

def clean_text(text):
    return re.sub(r'\s+', ' ', text).strip()

# Smaller chunks for faster processing
def chunk_text(text, max_length=200):
    sentences = text.split('.')
    chunks, chunk = [], ""
    for sentence in sentences:
        if len(chunk) + len(sentence) < max_length:
            chunk += sentence + "."
        else:
            chunks.append(chunk)
            chunk = sentence + "."
    if chunk:
        chunks.append(chunk)
    return chunks

# Optimized summarization
def summarize_text(text):
    text = clean_text(text)

    # LIMIT INPUT SIZE (VERY IMPORTANT)
    text = text[:800]

    chunks = chunk_text(text)
    summary = ""

    for chunk in chunks:
        if chunk.strip() == "":
            continue

        result = summarizer(
            chunk,
            max_length=40,
            min_length=10,
            num_beams=2,
            do_sample=False
        )
        summary += result[0]['summary_text'] + " "

    return summary.strip()

def translate_to_hindi(text):
    result = translator(text, max_length=512)
    return result[0]['translation_text']

# Simple QA (keyword-based)
def get_relevant_answer(summary, question):
    question_words = question.lower().split()
    match_count = sum(1 for word in question_words if word in summary.lower())

    if match_count > 0:
        return summary
    else:
        return "Relevant information not found in document."

# Read from TXT file
def read_text_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()
    except FileNotFoundError:
        print("File not found! Check path.")
        return ""

# Chatbot
def farmer_chatbot(document):
    print("\nAgricultural Assistant Ready!")
    print("Type 'exit' to stop.\n")

    print("Generating summary using PEGASUS (may take few seconds)...")
    summary = summarize_text(document)

    print("\nSummary Ready!\n")

    while True:
        question = input("Ask any Question: ")

        if question.lower() == "exit":
            print("Exiting... Thank you!")
            break

        answer = get_relevant_answer(summary, question)
        hindi_answer = translate_to_hindi(answer)

        print("\nAnswer:")
        print(answer)

        print("\n🇮🇳 Hindi Translation:")
        print(hindi_answer)

        print("\n" + "-" * 50)

#MAIN
if __name__ == "__main__":
    file_path = "1.txt"   # make sure this file is in same folder
    document = read_text_file(file_path)

    if document:
        farmer_chatbot(document)