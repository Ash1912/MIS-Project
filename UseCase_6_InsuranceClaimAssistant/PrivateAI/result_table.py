import csv
from ask import ask, tests

rows = []
for category, question in tests:
    print("Asking:", question)
    answer, source = ask(question)
    rows.append([category, question, answer, source, ""])

with open("results_table.csv", "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.writer(f)
    writer.writerow(["Category", "Question", "Answer from assistant", "Source PDF", "Correct? (Yes/No)"])
    writer.writerows(rows)

print("\nDone. Saved to results_table.csv")