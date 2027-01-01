import sentencepiece

class Tokenizer():
    def __init__(self, path):
        self.model_processor=sentencepiece.SentencePieceProcessor(model_file=path)

    def encode(self, text):
        return self.model_processor.encode(text)

tok=Tokenizer("checkpoints/tokenizer.model")

print(tok.encode("Hi I am Amit"))