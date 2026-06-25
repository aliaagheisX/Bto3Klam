import json
from pathlib import Path
from tqdm.auto import tqdm 

def conll_file_to_spans(text_pth: str, save_pth: str = None):
    samples = Path(text_pth).read_text(encoding="utf-8").split("\n \n")
    outputs = []

    for sentence in tqdm(samples):
        parts = [part.split(" ") for part in sentence.split("\n")] # [[word, e1, e2], [word, O]]
        tokenized_text = [part[0] for part in parts] # [word0, word1, ...]
        entities_per_token = [part[1:] for part in parts] # [[e1, e2], [O], ...]

        ner_spans = [] # start, end (inclusive), Token
        for start, entities in enumerate(entities_per_token):
            for entity in entities:
                if not entity.startswith("B-"): continue
                entity_inc = entity.replace("B-", "I-")
                
                end = start + 1
                while end < len(entities_per_token) and entity_inc in entities_per_token[end]:
                    end += 1
                end -= 1 # for incluvisive
                
                ner_spans.append([start, end, entity.replace("B-", "")])
        
        outputs.append({"tokenized_text": tokenized_text, "ner": ner_spans})

    if save_pth:
        with open(save_pth, "w", encoding="utf-8") as f:
            json.dump(outputs, f, ensure_ascii=False)
    return outputs


if __name__ == "__main__":
    conll_file_to_spans("data/raw/Wojood/Wojood1_1_nested/train.txt", "data/processed/wojood_train_spans.json")
    conll_file_to_spans("data/raw/Wojood/Wojood1_1_nested/test.txt", "data/processed/wojood_test_spans.json")
    conll_file_to_spans("data/raw/Wojood/Wojood1_1_nested/val.txt", "data/processed/wojood_val_spans.json")