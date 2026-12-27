
import json
import math
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from litellm import completion
from pydantic import BaseModel, Field

from evaluation.test import TestQuestion, load_tests
from implementation.answer import answer_question, fetch_context



load_dotenv(override=True)


# MODEL = "gemini/gemini-3.8-flash"
MODEL = "ollama/llama3.2:latest"

RESULTS_FILE = Path(__file__).parent / "answer_results.jsonl"


class RetrievalEval(BaseModel):
    """Evaluation metrics for retrieval performance."""

    mrr: float = Field(
        description="Average reciprocal rank across all keywords."
    )
    ndcg: float = Field(
        description="Average keyword-based nDCG across all keywords."
    )
    keywords_found: int = Field(
        description="Number of keywords found in retrieved documents."
    )
    total_keywords: int = Field(
        description="Total number of keywords."
    )
    keyword_coverage: float = Field(
        description="Percentage of keywords found."
    )


class AnswerEval(BaseModel):
    """LLM-as-a-judge evaluation of answer quality."""

    feedback: str = Field(
        description="Concise feedback comparing the generated answer "
                    "with the reference answer and retrieved context."
    )
    accuracy: float = Field(
        description="Factual correctness from 1 (wrong) to 5 (ideal). "
                    "Any factually wrong answer must score 1."
    )
    completeness: float = Field(
        description="Completeness from 1 to 5. Score 5 only when "
                    "all information from the reference is included."
    )
    relevance: float = Field(
        description="Relevance from 1 to 5. Score 5 only when "
                    "the answer directly addresses the question."
    )


def calculate_mrr(keyword: str, retrieved_docs: list) -> float:
    """Calculate reciprocal rank for a keyword."""

    keyword_lower = keyword.lower()

    for rank, doc in enumerate(retrieved_docs, start=1):
        if keyword_lower in doc.page_content.lower():
            return 1.0 / rank

    return 0.0


def calculate_dcg(relevances: list[int], k: int) -> float:
    """Calculate Discounted Cumulative Gain."""

    return sum(
        relevance / math.log2(rank + 1)
        for rank, relevance in enumerate(relevances[:k], start=2)
    )


def calculate_ndcg(
    keyword: str,
    retrieved_docs: list,
    k: int = 10,
) -> float:
    """Calculate keyword-based nDCG."""

    keyword_lower = keyword.lower()

    relevances = [
        1 if keyword_lower in doc.page_content.lower() else 0
        for doc in retrieved_docs[:k]
    ]

    dcg = calculate_dcg(relevances, k)
    ideal_relevances = sorted(relevances, reverse=True)
    idcg = calculate_dcg(ideal_relevances, k)

    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    test: TestQuestion,
    k: int = 10,
    retrieved_docs: list | None = None,
) -> RetrievalEval:
    """Evaluate retrieval performance for one question."""

    if retrieved_docs is None:
        retrieved_docs = fetch_context(test.question)

    mrr_scores = [
        calculate_mrr(keyword, retrieved_docs)
        for keyword in test.keywords
    ]

    ndcg_scores = [
        calculate_ndcg(keyword, retrieved_docs, k)
        for keyword in test.keywords
    ]

    total = len(test.keywords)

    found = sum(
        1 for score in mrr_scores if score > 0
    )

    return RetrievalEval(
        mrr=sum(mrr_scores) / total if total else 0.0,
        ndcg=sum(ndcg_scores) / total if total else 0.0,
        keywords_found=found,
        total_keywords=total,
        keyword_coverage=(
            found / total * 100 if total else 0.0
        ),
    )


def evaluate_answer(
    test: TestQuestion,
    retrieved_docs: list | None = None,
) -> tuple[AnswerEval, str, list]:
    """Generate and evaluate an answer using Gemini."""

    if retrieved_docs is None:
        retrieved_docs = fetch_context(test.question)

    generated_answer, retrieved_docs = answer_question(
        test.question,
        retrieved_docs=retrieved_docs,
    )

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    judge_messages = [
        {
            "role": "system",
            "content": """
You are an expert evaluator assessing RAG answer quality.

Evaluate the generated answer using:
1. The original question.
2. The reference answer.
3. The retrieved context.

Important rules:
- The retrieved context is the evidence available to the RAG system.
- Do not reward unsupported factual claims.
- A factually incorrect answer must receive accuracy 1.
- Only give a score of 5 for genuinely excellent answers.
- Do not penalize an answer for harmless wording differences.
- Evaluate the answer against the reference, not merely its wording.
""",
        },
        {
            "role": "user",
            "content": f"""
Question:
{test.question}

Generated Answer:
{generated_answer}

Reference Answer:
{test.reference_answer}

Retrieved Context:
{context}

Evaluate the answer on three dimensions:

1. Accuracy: How factually correct is the answer?
2. Completeness: Does it include all important information
   from the reference answer?
3. Relevance: Does it directly answer the question?

Provide feedback and scores from 1 to 5.
If the answer is factually wrong, accuracy must be 1.
""",
        },
    ]

    response = completion(
        model=MODEL,
        messages=judge_messages,
        response_format=AnswerEval,
    )

    answer_eval = AnswerEval.model_validate_json(
        response.choices[0].message.content
    )

    return answer_eval, generated_answer, retrieved_docs


def evaluate_all_retrieval():
    """Evaluate retrieval for all test questions."""

    tests = load_tests()
    total_tests = len(tests)

    for index, test in enumerate(tests):

        docs = fetch_context(test.question)

        result = evaluate_retrieval(
            test,
            retrieved_docs=docs,
        )

        progress = (index + 1) / total_tests

        yield test, result, progress


def load_completed_results() -> dict:
    """Load previously saved answer evaluations."""

    completed = {}

    if not RESULTS_FILE.exists():
        return completed

    with RESULTS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:
            if not line.strip():
                continue

            row = json.loads(line)
            completed[row["question"]] = row

    return completed


def evaluate_all_answers():
    """Evaluate all answers and save results for resuming."""

    tests = load_tests()
    completed = load_completed_results()

    total_tests = len(tests)

    for index, test in enumerate(tests):

        if test.question in completed:

            result = AnswerEval.model_validate(
                completed[test.question]["scores"]
            )

        else:

            docs = fetch_context(test.question)

            result, answer, docs = evaluate_answer(
                test,
                retrieved_docs=docs,
            )

            row = {
                "question": test.question,
                "category": test.category,
                "answer": answer,
                "scores": result.model_dump(),
                "sources": [
                    {
                        "source": doc.metadata.get("source", ""),
                        "content": doc.page_content,
                    }
                    for doc in docs
                ],
            }

            with RESULTS_FILE.open(
                "a",
                encoding="utf-8",
            ) as file:

                file.write(
                    json.dumps(row, ensure_ascii=False) + "\n"
                )

            completed[test.question] = row

        progress = (index + 1) / total_tests

        yield test, result, progress


def run_cli_evaluation(test_number: int):
    """Evaluate one test question from the command line."""

    tests = load_tests()

    if test_number < 0 or test_number >= len(tests):
        print(
            f"Error: test number must be between "
            f"0 and {len(tests) - 1}"
        )
        sys.exit(1)

    test = tests[test_number]

    line = "=" * 80

    print(f"\n{line}")
    print(f"Test #{test_number}")
    print(line)

    print(f"Question: {test.question}")
    print(f"Keywords: {test.keywords}")
    print(f"Category: {test.category}")
    print(f"Reference Answer: {test.reference_answer}")

    # Retrieve only once.
    print(f"\n{line}")
    print("Retrieval Evaluation")
    print(line)

    docs = fetch_context(test.question)

    retrieval = evaluate_retrieval(
        test,
        retrieved_docs=docs,
    )

    print(f"MRR: {retrieval.mrr:.4f}")
    print(f"nDCG: {retrieval.ndcg:.4f}")
    print(
        f"Keywords Found: "
        f"{retrieval.keywords_found}/{retrieval.total_keywords}"
    )
    print(
        f"Keyword Coverage: "
        f"{retrieval.keyword_coverage:.1f}%"
    )

    # Reuse the same retrieved documents.
    print(f"\n{line}")
    print("Answer Evaluation")
    print(line)

    result, answer, _ = evaluate_answer(
        test,
        retrieved_docs=docs,
    )

    print(f"\nGenerated Answer:\n{answer}")
    print(f"\nFeedback:\n{result.feedback}")

    print("\nScores:")
    print(f"  Accuracy: {result.accuracy:.2f}/5")
    print(f"  Completeness: {result.completeness:.2f}/5")
    print(f"  Relevance: {result.relevance:.2f}/5")

    print(f"\n{line}\n")


def main():
    """CLI entry point."""

    if len(sys.argv) != 2:
        print(
            "Usage: uv run -m evaluation.eval <test_number>"
        )
        sys.exit(1)

    try:
        test_number = int(sys.argv[1])
    except ValueError:
        print("Error: test number must be an integer.")
        sys.exit(1)

    run_cli_evaluation(test_number)


if __name__ == "__main__":
    main()
