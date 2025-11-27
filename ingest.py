# ingest.py
import csv
import json

CSV_FILE = "data/iitb_info.csv"
OUT_FILE = "data/iitb_info.jsonl"

def csv_to_jsonl():
    with open(CSV_FILE, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        with open(OUT_FILE, 'w', encoding='utf-8') as out:
            for row in reader:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    csv_to_jsonl()
    print("Converted CSV → JSONL:", OUT_FILE)
