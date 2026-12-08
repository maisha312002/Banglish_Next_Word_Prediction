r"""Banglish Keys: make the browser version of the app (free static hosting, no server needed).

Converts the model in model_bundle/ to ONNX, compresses it (int8, about 4x smaller) and builds the folder
web/ : the same page, but the model runs inside the visitor's browser (onnxruntime-web).

    python export_web.py            (run 2_prepare_model.bat first)
"""
import argparse
import json
import os
import shutil
import sys
import time
import warnings

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))


class MaskLM(torch.nn.Module):
    """input_ids, attention_mask, mask_pos -> vocabulary logits at the [MASK] position only (small output).
    The output matrix is stored transposed, as its own weight, so the ONNX converter does not merge it with the
    word embeddings and int8 compression can shrink both."""

    def __init__(self, m):
        super().__init__()
        self.m = m
        out = m.get_output_embeddings()
        self.wt = torch.nn.Parameter(out.weight.detach().t().contiguous().clone())
        self.b = torch.nn.Parameter(out.bias.detach().clone()) if getattr(out, "bias", None) is not None else None

    def forward(self, input_ids, attention_mask, mask_pos):
        h = self.m.base_model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        idx = mask_pos.view(-1, 1, 1).expand(-1, 1, h.shape[-1])
        h = h.gather(1, idx).squeeze(1)
        m = self.m
        if hasattr(m, "generator_predictions"):          # ELECTRA generator (BanglishBERT)
            h = m.generator_predictions(h)
        elif hasattr(m, "cls"):                          # BERT
            h = m.cls.predictions.transform(h)
        else:                                            # other models: use their own head
            return m.lm_head(h)
        logits = torch.matmul(h, self.wt)
        return logits + self.b if self.b is not None else logits


def export_onnx(model, path):
    wrapper = MaskLM(model).eval()
    ids = torch.tensor([[2, 10, 11, 4, 3], [2, 12, 4, 3, 0]], dtype=torch.long)
    att = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=torch.long)
    pos = torch.tensor([3, 2], dtype=torch.long)
    names = dict(input_names=["input_ids", "attention_mask", "mask_pos"], output_names=["logits"])
    axes = {"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "mask_pos": {0: "batch"},
            "logits": {0: "batch"}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(wrapper, (ids, att, pos), path, opset_version=17, dynamic_axes=axes, dynamo=False, **names)
        except Exception as e:  # newer torch: only the dynamo exporter
            print("Legacy exporter not available, using the new exporter:", str(e)[:120])
            b, s = torch.export.Dim("batch", min=1, max=4096), torch.export.Dim("seq", min=2, max=512)
            torch.onnx.export(wrapper, (ids, att, pos), path, opset_version=18, dynamo=True, external_data=False,
                              dynamic_shapes={"input_ids": {0: b, 1: s}, "attention_mask": {0: b, 1: s}, "mask_pos": {0: b}},
                              **names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=os.path.join(HERE, "model_bundle"))
    ap.add_argument("--out", default=os.path.join(HERE, "web"))
    ap.add_argument("--no-quantize", action="store_true", help="keep full precision (about 4x bigger download)")
    a = ap.parse_args()
    if not os.path.exists(os.path.join(a.bundle, "config.json")):
        sys.exit("model_bundle is empty. Run 2_prepare_model.bat first.")

    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    shutil.copytree(os.path.join(HERE, "frontend"), a.out)
    model_dir = os.path.join(a.bundle, "model")
    tok = AutoTokenizer.from_pretrained(model_dir)
    try:
        model = AutoModelForMaskedLM.from_pretrained(model_dir, attn_implementation="eager").eval()
    except (TypeError, ValueError):
        model = AutoModelForMaskedLM.from_pretrained(model_dir).eval()

    t0 = time.time()
    fp32 = os.path.join(a.out, "model_fp32.onnx")
    print("Converting the model to ONNX ...")
    export_onnx(model, fp32)
    final = os.path.join(a.out, "model.onnx")
    if a.no_quantize:
        os.replace(fp32, final)
    else:
        print("Compressing (int8) ...")
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quantize_dynamic(fp32, final, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
        os.remove(fp32)
    print(f"Model file: {os.path.getsize(final) / 1e6:.0f} MB ({time.time() - t0:.0f} s)")

    # tokenizer vocabulary, normalization rules and settings for the browser
    vocab = tok.get_vocab()
    V = model.get_input_embeddings().weight.shape[0]
    with open(os.path.join(a.out, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"vocab": {t: i for t, i in vocab.items() if i < V}, "unk_token": tok.unk_token, "cls_id": tok.cls_token_id,
                   "sep_id": tok.sep_token_id, "mask_id": tok.mask_token_id, "pad_id": tok.pad_token_id,
                   "vocab_size": V}, f, ensure_ascii=False)
    shutil.copy(os.path.join(a.bundle, "normalization.json"), os.path.join(a.out, "normalization.json"))
    cfg = json.load(open(os.path.join(a.bundle, "config.json"), encoding="utf-8"))
    cfg.update(mode="browser", quantized=not a.no_quantize)
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    shutil.copy(os.path.join(HERE, "deploy", "STATIC_README.md"), os.path.join(a.out, "README.md"))

    # check: the browser model must give the same suggestions as the full model
    import onnxruntime as ort
    from core import BanglishPredictor
    pred = BanglishPredictor(a.bundle, device="cpu")
    sess = ort.InferenceSession(final, providers=["CPUExecutionProvider"])
    tests = ["ami tomake", "tumi kemon", "aaj amar mon", "ami ekhon bari", "kal ki korbe", "tomar sathe kotha"]
    same1 = overlap = 0
    for t in tests:
        ctx = pred.context_ids(pred.prepare(t))
        ids = np.array([[pred.CLS] + ctx + [pred.MASK, pred.SEP]], dtype=np.int64)
        logits_o = sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids),
                                   "mask_pos": np.array([len(ctx) + 1], dtype=np.int64)})[0][0]
        logits_t = pred.mask_logits([ctx])[0].cpu().numpy()
        top_o, top_t = np.argsort(-logits_o)[:5], np.argsort(-logits_t)[:5]
        same1 += int(top_o[0] == top_t[0])
        overlap += len(set(top_o) & set(top_t))
    print(f"Check vs full model: same top-1 in {same1}/{len(tests)} contexts, top-5 overlap {overlap}/{5 * len(tests)}")
    size = sum(os.path.getsize(os.path.join(dp, fn)) for dp, _, fns in os.walk(a.out) for fn in fns) / 1e6
    print(f"\nDone. Browser version in {a.out} ({size:.0f} MB). Next: 5_publish_online.bat")


if __name__ == "__main__":
    main()
