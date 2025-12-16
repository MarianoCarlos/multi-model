import time

class SentenceBuilder:
    def __init__(self, pause_seconds=1.2):
        self.tokens = []
        self.last_token_time = time.time()
        self.pause_seconds = pause_seconds

    def add_token(self, token: str):
        now = time.time()

        # prevent rapid duplicates
        if self.tokens and self.tokens[-1] == token:
            self.last_token_time = now
            return

        self.tokens.append(token)
        self.last_token_time = now

    def check_pause(self):
        if not self.tokens:
            return None

        if time.time() - self.last_token_time >= self.pause_seconds:
            sentence = self._finalize()
            self.tokens.clear()
            return sentence

        return None

    def _finalize(self):
        words = []
        letter_buffer = []

        for t in self.tokens:
            # single letter
            if len(t) == 1 and t.isalpha():
                letter_buffer.append(t)
            else:
                if letter_buffer:
                    words.append("".join(letter_buffer))
                    letter_buffer.clear()
                words.append(t)

        if letter_buffer:
            words.append("".join(letter_buffer))

        return " ".join(words)
