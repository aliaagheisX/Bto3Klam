from pathlib import Path
import json
from collections import defaultdict


entities_dir = Path("../../data/raw/collected")

collected_events = list(e for pth in entities_dir.rglob("*events.txt") 
                                for e in pth.read_text(encoding="utf-8").split("\n"))

collected_products = list(e for pth in entities_dir.rglob("*products.txt") 
                                for e in pth.read_text(encoding="utf-8").split("\n"))


collected_places = json.loads(Path("../../data/processed/places_entities.json").read_text(encoding="utf-8"))


entity_type_to_entities = defaultdict(list)
entity_type_to_entities["EVENT"] = collected_events
entity_type_to_entities["PRODUCT"] = collected_products

for entry in collected_places:
    entity_type_to_entities[entry['entity_type']].append(entry['entity'])
