import sentencepiece

class Tokenizer():
    def __init__(self, path):
        self.model_processor=sentencepiece.SentencePieceProcessor(model_file=path)

    def encode(self, text):
        encoded= self.model_processor.encode(text)
        encoded= [self.model_processor.bos_id()] + encoded
        return encoded

    def decode(self, encoded: list):
        return self.model_processor.decode(encoded)

tok=Tokenizer("checkpoints/tokenizer.model")

print(tok.encode("Hi I am Amit"))