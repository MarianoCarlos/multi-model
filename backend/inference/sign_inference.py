from backend.inference.letter_classifier import LetterClassifier
from backend.inference.word_classifier import WordClassifier
from backend.inference.sentence_builder import SentenceBuilder
from backend.inference.final_combiner import FinalCombiner
from backend.inference.grammar_ai import GrammarAI


class SignInference:
    def __init__(self):
        self.letter_model = LetterClassifier()
        self.word_model = WordClassifier()

        self.letter_thresh = 0.65
        self.word_thresh = 0.75

        self.mode = "WORD"  # WORD or LETTER

        self.sentence_builder = SentenceBuilder(pause_seconds=1.2)
        self.final_combiner = FinalCombiner(paragraph_pause=3.0)

        # 🔥 Grammar AI (applied ONLY at final paragraph)
        self.grammar_ai = GrammarAI()

    # MODE TOGGLES
    def set_letter_mode(self):
        self.mode = "LETTER"
        print("✋ LETTER MODE ENABLED")

    def set_word_mode(self):
        self.mode = "WORD"
        print("🖐 WORD MODE ENABLED")

    def predict(self, frame):
        token = None

        # LETTER MODE
        if self.mode == "LETTER":
            letter, l_conf = self.letter_model.predict(frame)
            if letter and l_conf > self.letter_thresh:
                token = letter

        # WORD MODE
        elif self.mode == "WORD":
            word, w_conf = self.word_model.predict(frame)
            if word and w_conf > self.word_thresh:
                token = word

        # ADD TOKEN
        if token:
            self.sentence_builder.add_token(token)
            return token

        # SENTENCE COMPLETE (short pause)
        sentence = self.sentence_builder.check_pause()
        if sentence:
            self.final_combiner.add_sentence(sentence)
            return f"[SENTENCE]{sentence}"

        # PARAGRAPH COMPLETE (long pause) → APPLY GRAMMAR AI
        paragraph = self.final_combiner.check_finalize()
        if paragraph:
            corrected = self.grammar_ai.correct(paragraph)
            return f"[FINAL]{corrected}"

        return None
