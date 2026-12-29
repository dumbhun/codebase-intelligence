from app.retrieval import CodeRetriever
from app.generation import generate_answer

def make_context(results):
    blocks = []
    for n, item in enumerate(results, 1):
        blocks.append(
            f"[E{n}]\\nFunction: {item['name']}\\n"
            f"File: {item['file']}\\n"
            f"Lines: {item.get('start_line')} - {item.get('end_line')}\\n"
            f"Similarity: {item['similarity']:.4f}\\n"
            f"Calls: {item.get('calls', [])}\\nCode:\\n{item['code']}"
        )
    return "\\n\\n".join(blocks)

def main():
    print("Initializing Codebase Intelligence...")
    retriever = CodeRetriever()
    print("Ready. Type exit to quit.")
    while True:
        query = input("\\nAsk a question: ").strip()
        if query.lower() == "exit":
            break
        if not query:
            continue
        try:
            results = retriever.search(query, top_k=7, min_score=0.15)
            if not results:
                print("Insufficient relevant source code retrieved.")
                continue
            answer = generate_answer(query, make_context(results))
            print("\\n" + answer)
            print("\\nRetrieved source:")
            for item in results:
                print(f"- {item['name']} | {item['file']} | "
                      f"{item.get('start_line')}-{item.get('end_line')} | "
                      f"{item['similarity']:.3f}")
        except Exception as exc:
            print("Error:", exc)

if __name__ == "__main__":
    main()
