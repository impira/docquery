from types import SimpleNamespace

import torch
from transformers import BertTokenizerFast, LayoutLMConfig, LayoutLMForQuestionAnswering
from transformers.modeling_outputs import QuestionAnsweringModelOutput
from transformers.utils import ModelOutput

from docquery.ext.pipeline_document_question_answering import DocumentQuestionAnsweringPipeline, ModelType


def test_document_qa_packs_all_pages_and_overlapping_spans(tmp_path, monkeypatch):
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "where", "noise", "target"]
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("\n".join(words) + "\n", encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    model = LayoutLMForQuestionAnswering(
        LayoutLMConfig(vocab_size=len(words), hidden_size=16, num_attention_heads=2, num_hidden_layers=1)
    )
    target = tokenizer.convert_tokens_to_ids("target")

    def predict(input_ids, bbox, attention_mask, token_type_ids):
        logits = (input_ids == target).float() * 20
        return QuestionAnsweringModelOutput(start_logits=logits, end_logits=logits)

    monkeypatch.setattr(model, "forward", predict)
    qa = DocumentQuestionAnsweringPipeline(model=model, tokenizer=tokenizer, framework="pt")
    box = [0, 0, 100, 100]
    pages = [(None, [("noise", box)] * 9), (None, [("noise", box)] * 8 + [("target", box)])]

    (answer,) = qa(image=pages, question="where", max_seq_len=9, doc_stride=1, max_answer_len=1)

    assert answer["answer"] == "target"
    assert answer["page"] == 1
    assert answer["word_ids"] == [8]


def test_document_qa_decodes_generated_sequences_from_the_forward_mapping():
    qa = object.__new__(DocumentQuestionAnsweringPipeline)
    qa.model_type = ModelType.VisionEncoderDecoder
    qa.model = SimpleNamespace(generate=lambda: ModelOutput(sequences=torch.tensor([[1]])))

    def decode(sequences):
        assert sequences.tolist() == [[1]]
        return ["<s_docvqa><s_answer>target</s_answer></s>"]

    qa.tokenizer = SimpleNamespace(batch_decode=decode, eos_token="</s>", pad_token="<pad>")
    result = qa._forward({"is_last": True})

    assert result.pop("is_last") is True
    assert qa.postprocess([result]) == [{"answer": "target"}]
