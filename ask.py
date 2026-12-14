"""Poser une question en ligne de commande (test rapide sans interface).

Usage : py ask.py "Que peut-on visiter a Carthage ?"
"""
import sys

from src.rag_pipeline import answer_question


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Question : ")
    result = answer_question(question)

    print("\n[6] Retrieval : chunks recuperes")
    for i, chunk in enumerate(result["chunks"], start=1):
        print(f"  {i}. {chunk['source']}, p. {chunk['page']} "
              f"(similarite {chunk['score']:.2f}) : {chunk['text'][:100]!r}...")

    print("\n[8] Reponse :")
    print(result["answer"])
    if result["sources"]:
        print("\nSources : " + " ; ".join(result["sources"]))


if __name__ == "__main__":
    main()
