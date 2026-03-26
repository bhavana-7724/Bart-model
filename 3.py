from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# -------------------------------
# LOAD MODELS
# -------------------------------
print("Loading models... Please wait...")

device = 0 if torch.cuda.is_available() else -1

# Summarization
summarizer = pipeline("text2text-generation", model="t5-base", device=device)

# Question Answering
qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", device=device)

# Translation (UPDATED FIX)
translator_tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
translator_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

print("Models loaded successfully!")


# -------------------------------
# LOAD DOCUMENT
# -------------------------------
def load_document(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print("File not found! Please check the file path.")
        exit()


# -------------------------------
# SUMMARIZATION
# -------------------------------
def summarize_text(text):
    text = text[:1000]

    prompt = "summarize: " + text

    result = summarizer(
        prompt,
        max_length=150,
        do_sample=False
    )

    return result[0]['generated_text']


# -------------------------------
# QUESTION ANSWERING
# -------------------------------
def answer_question(context, question):
    context = context[:1000]

    prompt = f"""
    Answer the question based only on the given context.
    Give a short and clear answer.

    Context: {context}

    Question: {question}
    """

    result = qa_pipeline(prompt, max_length=120)

    answer = result[0]['generated_text'].strip()

    # Clean unwanted text
    answer = answer.replace("Hindi -", "").strip()

    return answer


# -------------------------------
# TRANSLATE TO HINDI (FIXED)
# -------------------------------
def translate_to_hindi(text):
    try:
        inputs = translator_tokenizer(
            text,
            return_tensors="pt",
            src_lang="eng_Latn"   # important fix
        )

        translated_tokens = translator_model.generate(
            **inputs,
            forced_bos_token_id=translator_tokenizer.convert_tokens_to_ids("hin_Deva"),  # FIXED
            max_length=200
        )

        result = translator_tokenizer.batch_decode(
            translated_tokens,
            skip_special_tokens=True
        )[0]

        return result

    except Exception as e:
        return f"Translation error: {str(e)}"


# -------------------------------
# MAIN CHATBOT FUNCTION
# -------------------------------
def agriculture_chatbot(file_path):
    print("\nLoading agricultural document...")
    document = load_document(file_path)

    print("\nGenerating Summary...\n")
    summary = summarize_text(document)
    print("Summary:")
    print(summary)

    print("\nAsk your questions (type 'exit' to quit):")

    while True:
        question = input("\nYou: ")

        if question.lower() == "exit":
            print("Exiting chatbot...")
            break

        # Get answer
        answer = answer_question(document, question)

        print("\nAnswer (English):")
        print(answer)

        # Translate to Hindi
        hindi = translate_to_hindi(answer)

        print("\nAnswer (Hindi):")
        print(hindi)


# -------------------------------
# RUN PROGRAM
# ----------------------------from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# -------------------------------
# LOAD MODELS
# -------------------------------
print("Loading models... Please wait...")

device = 0 if torch.cuda.is_available() else -1

# Summarization
summarizer = pipeline("text2text-generation", model="t5-base", device=device)

# Question Answering
qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", device=device)

# Translation
translator_tokenizer = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M")
translator_model = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")

print("Models loaded successfully!")


# -------------------------------
# LOAD DOCUMENT
# -------------------------------
def load_document(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        print("File not found! Please check the file path.")
        exit()


# -------------------------------
# SUMMARIZATION
# -------------------------------
def summarize_text(text):
    text = text[:1000]

    prompt = "summarize: " + text

    result = summarizer(
        prompt,
        max_length=150,
        do_sample=False
    )

    return result[0]['generated_text']


# -------------------------------
# QUESTION ANSWERING
# -------------------------------
def answer_question(context, question):
    context = context[:1000]

    prompt = f"""
    Answer the question based only on the given context.
    Give a short and clear answer.

    Context: {context}

    Question: {question}
    """

    result = qa_pipeline(prompt, max_length=120)

    answer = result[0]['generated_text'].strip()

    # Clean unwanted text
    answer = answer.replace("Hindi -", "").strip()

    return answer


# -------------------------------
# TRANSLATE TO HINDI (FINAL FIX)
# -------------------------------
def translate_to_hindi(text):
    try:
        # ✅ Correct way for your version
        translator_tokenizer.src_lang = "eng_Latn"

        inputs = translator_tokenizer(
            text,
            return_tensors="pt"
        )

        translated_tokens = translator_model.generate(
            **inputs,
            forced_bos_token_id=translator_tokenizer.convert_tokens_to_ids("hin_Deva"),
            max_length=200
        )

        result = translator_tokenizer.batch_decode(
            translated_tokens,
            skip_special_tokens=True
        )[0]

        return result

    except Exception as e:
        return f"Translation error: {str(e)}"


# -------------------------------
# MAIN CHATBOT FUNCTION
# -------------------------------
def agriculture_chatbot(file_path):
    print("\nLoading agricultural document...")
    document = load_document(file_path)

    print("\nGenerating Summary...\n")
    summary = summarize_text(document)
    print("Summary:")
    print(summary)

    print("\nAsk your questions (type 'exit' to quit):")

    while True:
        question = input("\nYou: ")

        if question.lower() == "exit":
            print("Exiting chatbot...")
            break

        # Get answer
        answer = answer_question(document, question)

        print("\nAnswer (English):")
        print(answer)

        # Translate to Hindi
        hindi = translate_to_hindi(answer)

        print("\nAnswer (Hindi):")
        print(hindi)


# -------------------------------
# RUN PROGRAM
# -------------------------------
if __name__ == "__main__":
    file_path = "1.txt"
    agriculture_chatbot(file_path)
if __name__ == "__main__":
    file_path = "1.txt"
    agriculture_chatbot(file_path)