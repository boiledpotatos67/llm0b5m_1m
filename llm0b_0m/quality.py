class LanguageID:
    def __init__(self, repo="facebook/fasttext-language-identification", filename="model.bin"):
        try:
            import fasttext
        except ImportError as e:
            raise SystemExit("language id needs fasttext: pip install fasttext-predict") from e
        from huggingface_hub import hf_hub_download
        self.model = fasttext.load_model(hf_hub_download(repo, filename))

    def predict(self, text):
        labels, scores = self.model.predict(text.replace("\n", " ")[:4000], k=1)
        return labels[0].replace("__label__", ""), float(scores[0])


class ScoreClassifier:
    # regression classifiers like fineweb-edu: score 0..5 per document
    def __init__(self, model, device=None, max_tokens=512, batch_size=32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()
        if self.device == "cuda":
            self.model.half()
        self.max_tokens, self.batch_size = max_tokens, batch_size

    def scores(self, texts):
        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tok(texts[i:i + self.batch_size], return_tensors="pt", padding="longest", truncation=True,
                           max_length=self.max_tokens).to(self.device)
            with self.torch.no_grad():
                out.extend(self.model(**enc).logits.float().reshape(-1).tolist())
        return out
