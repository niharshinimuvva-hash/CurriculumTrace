import json
import csv
import time
import os
import psutil
import numpy as np
import re

from pathlib import Path
from answer import retrieve, generate_answer

QUESTIONS_PATH = Path("evaluation/evaluation_questions.json")
RESULTS_PATH = Path("results/evaluation_results.csv")

def load_questions():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

def load_document_data():
    chunks = []

    with open("data/chunks.jsonl", "r", encoding="utf-8") as file:
        for line in file:
            chunks.append(json.loads(line))

    vectors = np.load("data/embeddings.npy")

    return chunks, vectors

def normalize(text):
    text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())

    # Treat leading-zero numbers as equivalent: 03 = 3
    text = re.sub(r"\b0+(\d+)\b", r"\1", text)

    return " ".join(text.split())

def is_abstention(answer):
    text = normalize(answer)

    phrases = [
        "not specified",
        "not provided",
        "not mentioned",
        "not available",
        "cannot be determined",
        "insufficient evidence",
        "information is absent",
        "does not provide",
        "does not mention",
        "not stated",
        "not contained in the document"
    ]

    return any(phrase in text for phrase in phrases)

def check_correctness(question, result):
    answer = normalize(result.get("answer", ""))

    if question["category"] == "unanswerable":
        return is_abstention(answer)

    if is_abstention(answer) or not answer:
        return False

    expected = question["expected_answer"]

    if not expected:
        return False

    expected_parts = [
        normalize(part)
        for part in expected.split(";")
    ]

    for part in expected_parts:
        pattern = r"(?<!\w)" + re.escape(part) + r"(?!\w)"

        if not re.search(pattern, answer):
            return False

    return True

def get_memory_mb():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_evaluation():
    questions = load_questions()
    chunks, vectors = load_document_data()
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    results = []
    total_time = 0
    correct_count = 0
    hallucination_count = 0
    max_memory = get_memory_mb()

    print(f"\nStarting evaluation of {len(questions)} questions...\n")

    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {question['question']}")

        start_time = time.perf_counter()

        retrieved = retrieve(question["question"], chunks, vectors)
        result = generate_answer(question["question"], retrieved)

        elapsed = time.perf_counter() - start_time
        total_time += elapsed

        correct = check_correctness(question, result)

        if correct:
            correct_count += 1

        if question["category"] == "unanswerable":
            if not is_abstention(result.get("answer", "")):
                hallucination_count += 1

        max_memory = max(max_memory, get_memory_mb())

        cited_ids = result.get("source_ids", [])

        cited_pages = []
        for item in retrieved:
            chunk = item["chunk"]
            if chunk["chunk_id"] in cited_ids:
                cited_pages.append(chunk["pdf_page"])

        expected_pages = question.get("expected_pages", [])
        citation_match = (
            all(page in cited_pages for page in expected_pages)
            if expected_pages else not cited_pages
        )

        row = {
            "id": question["id"],
            "category": question["category"],
            "question": question["question"],
            "expected_answer": question["expected_answer"],
            "generated_answer": result.get("answer", ""),
            "answerable": result.get("answerable", ""),
            "correct": correct,
            "response_time_seconds": round(elapsed, 2),
            "cited_pages": cited_pages,
            "expected_pages": expected_pages,
            "citation_page_match": citation_match,
            "reason": result.get("reason", "")
        }

        results.append(row)

        print(f"Answer: {result.get('answer', '')}")
        print(f"Correct: {correct} | Time: {elapsed:.2f}s")
        print("-" * 60)

    with open(RESULTS_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    total = len(questions)
    unanswerable_total = sum(
        q["category"] == "unanswerable" for q in questions
    )

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total questions: {total}")
    print(f"Correct answers: {correct_count}")
    print(f"Accuracy: {correct_count / total * 100:.2f}%")
    print(f"Average response time: {total_time / total:.2f} seconds")
    print(f"Unanswerable questions: {unanswerable_total}")
    print(f"Hallucinations: {hallucination_count}")
    print(
        f"Hallucination rate: "
        f"{hallucination_count / unanswerable_total * 100:.2f}%"
        if unanswerable_total else "Hallucination rate: N/A"
    )
    print(f"Maximum sampled Python memory: {max_memory:.2f} MB")
    print(f"Results saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    run_evaluation()