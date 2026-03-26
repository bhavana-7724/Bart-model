import os
from transformers import pipeline

class AgriAssistant:
    def __init__(self, filename):
        print("Starting Smart Agri-AI System...")

        self.doc_content = self._load_file(filename)

        # QA model
        self.qa_model = pipeline(
            "question-answering",
            model="deepset/roberta-base-squad2"
        )

        # Translator
        self.translator = pipeline(
            "translation_en_to_hi",
            model="Helsinki-NLP/opus-mt-en-hi"
        )

        # Default fallback answers
        self.default_answers = {
            "agriculture": "Agriculture is the practice of cultivating crops and raising animals to produce food, fiber, and useful products."
        }

        print("System Ready!\n")

    def _load_file(self, filename):
        if not os.path.exists(filename):
            return ""
        with open(filename, "r", encoding="utf-8") as f:
            return " ".join(f.read().split())

    # SMART CONTEXT RETRIEVAL (UPDATED)
    def _get_relevant_context(self, question):
        sentences = self.doc_content.split(". ")

        # Remove useless words
        stopwords = {
            "what", "is", "are", "the", "of", "in", "on", "a", "an",
            "to", "for", "and", "does", "how"
        }

        keywords = [
            word for word in question.lower().split()
            if word not in stopwords
        ]

        relevant = []

        for s in sentences:
            score = sum(1 for word in keywords if word in s.lower())
            if score > 0:
                relevant.append((score, s))

        # Sort by relevance
        relevant = sorted(relevant, key=lambda x: x[0], reverse=True)

        return ". ".join([s for _, s in relevant[:10]])

    # RESPONSE GENERATION
    def get_response(self, question):
        if not self.doc_content:
            return "No data.", "डेटा उपलब्ध नहीं है।"

        context = self._get_relevant_context(question)

        # Fallback if nothing found
        if not context.strip():
            for key in self.default_answers:
                if key in question.lower():
                    eng = self.default_answers[key]
                    hi = self.translator(eng)[0]['translation_text']
                    return eng, hi
            return "Not found in document.", "दस्तावेज़ में नहीं मिला"

        # Extract answer
        result = self.qa_model(question=question, context=context)
        answer = result['answer'].strip()

        # Weak answer → fallback to context
        if len(answer.split()) < 5:
            answer = context[:300]

        # Force short answer (2–3 lines)
        sentences = answer.split(". ")
        short_answer = ". ".join(sentences[:2])

        # Translate
        hindi = self.translator(short_answer)[0]['translation_text']

        return short_answer, hindi


# MAIN PROGRAM
if __name__ == "__main__":
    FILE_NAME = "1.txt"

    bot = AgriAssistant(FILE_NAME)

    if bot.doc_content:
        while True:
            print("\n" + "-"*50)
            user_q = input("Farmer Question (type 'exit' to quit): ")

            if user_q.lower() == 'exit':
                break

            # Convert keyword input to question
            if "?" not in user_q:
                user_q = f"What is {user_q}?"

            eng, hi = bot.get_response(user_q)

            print("\n" + "="*60)
            print("ENGLISH ANSWER:\n", eng)
            print("\nHINDI ANSWER:\n", hi)
            print("="*60)
    else:
        print("Please add '1.txt' file and restart.")