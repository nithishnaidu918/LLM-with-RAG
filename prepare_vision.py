"""Download the pinned CLIP inference files on a connected machine."""
from huggingface_hub import snapshot_download
from vision import MODEL_ID, REVISION

if __name__ == "__main__":
    snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=[
        "config.json", "preprocessor_config.json", "tokenizer_config.json",
        "special_tokens_map.json", "tokenizer.json", "merges.txt", "vocab.json",
        "pytorch_model.bin",
    ])
