"""Offline integration test with random weights and a minimal tokenizer."""
import tempfile
from control import examples
import position_qa as qa
from transformers import Qwen2Config, Qwen2ForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers
import torch

torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as tmp:
    qa.ROOT = root = qa.Path(tmp)
    qa.os.environ["QA_MODEL"] = tmp
    tokenizer = Tokenizer(models.WordLevel({"[UNK]":0,"[EOS]":1,"room":2},unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token="[UNK]",eos_token="[EOS]")
    tok.chat_template = "{{ messages[0]['content'] }}"
    tok.save_pretrained(tmp)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=3, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,eos_token_id=1,bos_token_id=0))
    model.save_pretrained(tmp)
    with qa.gzip.open(root/qa.NAME, "wt") as f:
        for item in list(examples())[:2]:
            print(qa.json.dumps(item), file=f)
    qa.run(1)
    cache = next((root/"qwen_results").glob("line_*.json"))
    stamp = cache.stat().st_mtime_ns
    qa.run(2)
    assert stamp == cache.stat().st_mtime_ns
    assert len(qa.pd.read_csv(root/"qwen_results"/"predictions.csv")) == 24
    print("Offline inference and resume passed")

