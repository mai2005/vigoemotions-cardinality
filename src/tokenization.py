"""ViSoBERT tokenizer built directly on the model's SentencePiece file.

Why: with some transformers versions (observed with 5.23), AutoTokenizer("uitnlp/visobert") returns a Rust-BPE conversion whose
segmentation differs from the real SentencePiece model on ~98% of samples ("xem" -> "▁x"+"em"),
which is NOT what the model was pretrained with. This class reproduces what the slow
XLMRobertaTokenizer does: sp ids are shifted by the fairseq offset (+1; spm id 0 -> <unk>=3),
with <s>=0, <pad>=1, </s>=2.
"""
import sentencepiece as spm
from huggingface_hub import hf_hub_download


class SPTokenizer:
    cls_token_id, pad_token_id, sep_token_id, unk_token_id = 0, 1, 2, 3
    OFFSET = 1

    def __init__(self, model_name="uitnlp/visobert"):
        path = hf_hub_download(model_name, "sentencepiece.bpe.model")
        self.sp = spm.SentencePieceProcessor(model_file=path)

    def ids(self, text):
        return [i + self.OFFSET if i else self.unk_token_id for i in self.sp.encode(text)]

    def __call__(self, texts, max_length=None, **_ignored):
        out = []
        for t in texts:
            body = self.ids(t)
            if max_length:
                body = body[: max_length - 2]
            out.append([self.cls_token_id] + body + [self.sep_token_id])
        return {"input_ids": out}
