import time


class FinalCombiner:
    def __init__(self, paragraph_pause=3.0):
        self.sentences = []
        self.last_time = time.time()
        self.paragraph_pause = paragraph_pause

    def add_sentence(self, sentence: str):
        self.sentences.append(sentence)
        self.last_time = time.time()

    def check_finalize(self):
        if not self.sentences:
            return None

        if time.time() - self.last_time >= self.paragraph_pause:
            paragraph = " ".join(self.sentences)
            self.sentences.clear()
            return paragraph

        return None
