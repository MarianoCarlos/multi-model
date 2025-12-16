from transformers import T5Tokenizer, T5ForConditionalGeneration

class GrammarAI:
    def __init__(self):
        self.tokenizer = T5Tokenizer.from_pretrained("t5-small")
        self.model = T5ForConditionalGeneration.from_pretrained("t5-small")
        self.model.eval()

    def correct(self, text: str) -> str:
        """
        Applies grammar correction to a paragraph.
        """
        prompt = f"correct grammar: {text}"

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=128,
            truncation=True
        )

        outputs = self.model.generate(
            **inputs,
            max_length=128,
            num_beams=4,
            early_stopping=True
        )

        corrected = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return corrected
