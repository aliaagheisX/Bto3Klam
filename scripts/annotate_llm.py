import dotenv
import asyncio
import json
import pandas as pd
from pathlib import Path
from langchain.chat_models import init_chat_model
from tqdm.auto import tqdm
from time import sleep
dotenv.load_dotenv()


BATCH_INSIDE_PROMPT_SZ = 3
BATCH_SZ = 5
START_FORM_BATCH = 1

PROMPT_PATH = Path("src/prompts/annotating.txt")


def build_prompt(template: str, sentences: list[tuple[int, str]]) -> str:
    lines = []
    for idx, text in sentences:
        lines.append(f"Sentence {idx}: ")
        lines.extend([f"\t{word}" for word in text.split(" ")])
    
    return template.format(batch_input="\n".join(lines))


def parse_response(content: str) -> list[dict]:
    content = content.strip()
    content = content.replace("```json", "")
    content = content.replace("```", "")
    return json.loads(content)


async def process_batch(llm, template: str, sentences: list[tuple[int, str]]) -> list[dict]:
    prompt = build_prompt(template, sentences)
    response = await llm.ainvoke(prompt)
    if isinstance(response.content, str):
        return parse_response(response.content)
    return parse_response(response.content[0]['text'])


async def main(input_path: Path, output_path: Path, model: str) -> None:
    if str(input_path).endswith(".parquet"):
        df = pd.read_parquet(input_path)
    else:
        df = pd.read_csv(input_path)
        
    sentences = list(enumerate(df["clean_text"].tolist()))

    template = PROMPT_PATH.read_text(encoding="utf-8")
    llm = init_chat_model(
        model="openai/gpt-oss-120b", # Use the exact model ID OpenRouter expects
        model_provider="openai",     # Force LangChain to use the OpenAI integration
        base_url="https://openrouter.ai/api/v1", # Point it to OpenRouter instead of OpenAI
        temperature=0
    )

    prompt_batches = [
        sentences[i:i + BATCH_INSIDE_PROMPT_SZ]
        for i in range(0, len(sentences), BATCH_INSIDE_PROMPT_SZ)
    ]
    

    output_path.parent.mkdir(parents=True, exist_ok=True)

    for i in tqdm(range(START_FORM_BATCH*BATCH_SZ, len(prompt_batches), BATCH_SZ)):
        chunk = prompt_batches[i:i + BATCH_SZ]

        results = await asyncio.gather(
            *(process_batch(llm, template, batch) for batch in chunk),
            return_exceptions=True,
        )

        with output_path.open("a", encoding="utf-8") as f:
            for result in results:
                if isinstance(result, Exception):
                    print(f"batch failed: {result}")
                    continue
                for item in result:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
        # sleep(60+20)

if __name__ == "__main__":
    asyncio.run(main(
        input_path=Path("data/raw/Arabic_Dialect_Identification/val_filtered.csv"),
        output_path=Path("data/raw/Arabic_Dialect_Identification/val_filtered_annotation.jsonl"),
        model="openrouter:openai/gpt-oss-120b",
    ))