import json
data = json.loads(open("eval_results/generated_answers.json").read())
entry = next(e for e in data if e["query_id"] == "q0004")
print(type(entry["gold_module"]), entry["gold_module"])