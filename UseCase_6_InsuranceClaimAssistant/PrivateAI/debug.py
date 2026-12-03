from ask import db

question = input("Question: ")
results = db.similarity_search_with_score(question, k=5)
for i, (r, score) in enumerate(results, 1):
    print(f"\n--- Chunk {i} | score {score:.3f} | {r.metadata.get('source')} ---")
    print(r.page_content)