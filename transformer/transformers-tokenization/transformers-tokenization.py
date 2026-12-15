class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token]
        
        unique_words = set()
        for text in texts:
            words = (text.lower().split(" "))
            unique_words.update(words)

        sorted_words = sorted(unique_words)

        for i, token in enumerate(special_tokens):
            self.word_to_id[token] = i
            self.id_to_word[i] = token 

        for word in sorted_words:
            last_idx = len(self.word_to_id)
            self.word_to_id[word] = last_idx
            self.id_to_word[last_idx] = word 

        self.vocab_size = len(self.id_to_word)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        words = text.lower().split()
        unk_id = self.word_to_id[self.unk_token]
        return [self.word_to_id.get(word, unk_id) for word in words]

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        return " ".join(self.id_to_word.get(id, self.unk_token) for id in ids)