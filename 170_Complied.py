
import os
import json
from pathlib import Path

import matplotlib.pyplot as plt
from pypdf import PdfReader
from docx import Document
import ollama


CATEGORIES = {
    "Images": [".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp"],
    "Documents": [".pdf", ".docx", ".doc", ".txt", ".pptx"],
    "Spreadsheets": [".xlsx", ".csv"],
    "Python Files": [".py"],
    "Videos": [".mp4", ".mkv", ".mov", ".avi"],
    "Audio": [".mp3", ".wav", ".aac", ".flac"],
    "Archives": [".zip", ".rar", ".tar", ".gz", ".7z"]
}

SUPPORTED_FILES = {
    extension
    for extensions in CATEGORIES.values()
    for extension in extensions
}

AI_SUPPORTED_FILES = {".txt", ".pdf", ".docx"}


# File detection and categorization

def get_category(file_path):
    extension = Path(file_path).suffix.lower()

    for category, extensions in CATEGORIES.items():
        if extension in extensions:
            return category

    return "Other"


def find_relevant_files(folder_path):
    relevant_files = []

    for current_folder, _, filenames in os.walk(folder_path):
        for filename in filenames:
            file_ext = os.path.splitext(filename)[1].lower()

            if file_ext in SUPPORTED_FILES:
                file_path = os.path.join(current_folder, filename)

                try:
                    relevant_files.append({
                        "name": filename,
                        "extension": file_ext,
                        "size": os.path.getsize(file_path),
                        "path": file_path,
                        "category": get_category(file_path)
                    })

                except OSError as error:
                    print(f"Could not access {filename}: {error}")

    return relevant_files


# AI document interpretation

def extract_text(path):
    path = Path(path)

    if path.suffix.lower() == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")

    if path.suffix.lower() == ".pdf":
        return "\n".join(
            p.extract_text() or "" for p in PdfReader(path).pages
        )

    if path.suffix.lower() == ".docx":
        return "\n".join(
            p.text for p in Document(path).paragraphs
        )

    raise ValueError("Unsupported file type")


def analyze_text(text):
    response = ollama.generate(
        model="llama3.2",
        prompt=f"""
        Analyze this document and return JSON containing:
        - category: the main topic
        - keywords: a list of 5-10 relevant keywords
        - summary: a short summary

        Document:
        {text[:12000]}
        """,
        format="json"
    )

    return json.loads(response.response)


def categorize_text(text):
    return analyze_text(text)["category"]


def extract_keywords(text):
    return analyze_text(text)["keywords"]


def summarize_text(text):
    return analyze_text(text)["summary"]


def interpret_file(path):
    text = extract_text(path)

    if not text.strip():
        raise ValueError("No readable text found")

    result = analyze_text(text)
    result["filename"] = Path(path).name

    return result


def analyze_files(file_list):
    for file_info in file_list:
        if file_info["extension"] in AI_SUPPORTED_FILES:
            print(f"Analyzing: {file_info['name']}")

            try:
                result = interpret_file(file_info["path"])

                file_info["topic"] = result.get("category", "Unknown")
                file_info["keywords"] = result.get("keywords", [])
                file_info["summary"] = result.get("summary", "")

            except Exception as error:
                print(f"Analysis failed: {error}")
                file_info["analysis_error"] = str(error)

    return file_list


# File statistics

def calculate_statistics(file_list):
    category_counts = {}
    category_sizes = {}

    for file_info in file_list:
        category = file_info["category"]

        if category not in category_counts:
            category_counts[category] = 0
            category_sizes[category] = 0

        category_counts[category] += 1
        category_sizes[category] += file_info["size"]

    return category_counts, category_sizes


def display_summary(category_counts, category_sizes):
    if not category_counts:
        print("No supported files found. Nothing to organize.")
        return False

    print("\n--- Folder Summary ---")

    for category in category_counts:
        count = category_counts[category]
        size_kb = category_sizes[category] / 1024

        print(
            f"{category}: {count} files | "
            f"Total Size: {size_kb:.2f} KB"
        )

    print(f"\nTotal Files: {sum(category_counts.values())}")
    print(f"Total Size: {sum(category_sizes.values()) / 1024:.2f} KB")

    return True


# Data visualization

def create_chart(category_counts):
    if not category_counts:
        return

    categories = list(category_counts.keys())
    counts = list(category_counts.values())

    plt.figure(figsize=(7, 4))
    plt.bar(categories, counts, color="royalblue")
    plt.xlabel("File Categories")
    plt.ylabel("Number of Files")
    plt.title("File Count by Category")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.show()


# Organization report

def save_report(file_list, output_filename="organization_plan.txt"):
    output_path = Path(output_filename)
    counter = 1

    while output_path.exists():
        output_path = Path(
            f"organization_plan_{counter}.txt"
        )
        counter += 1

    with open(output_path, "x", encoding="utf-8") as file:
        file.write("--- File Organization Plan ---\n")
        file.write("This is a plan only. No files have been moved.\n\n")

        if not file_list:
            file.write("No files to organize.\n")

        for file_info in file_list:
            file.write(f"File: {file_info['name']}\n")
            file.write(f"Current Path: {file_info['path']}\n")
            file.write(f"Category: {file_info['category']}\n")
            file.write(f"Size: {file_info['size'] / 1024:.2f} KB\n")

            suggested_folder = file_info["category"]

            if "topic" in file_info:
                file.write(f"Topic: {file_info['topic']}\n")
                file.write(f"Keywords: {file_info['keywords']}\n")
                file.write(f"Summary: {file_info['summary']}\n")

                suggested_folder += f"/{file_info['topic']}"

            if "analysis_error" in file_info:
                file.write(
                    f"AI Analysis Error: {file_info['analysis_error']}\n"
                )

            file.write(f"Suggested Folder: {suggested_folder}/\n")
            file.write("-" * 50 + "\n\n")

    print(f"\nReport saved to: {output_path.resolve()}")


# Main program

def main():
    print("--- AI File Organizer ---")

    folder = input("Enter the folder path: ").strip().strip('"')
    folder = Path(folder).expanduser()

    if not folder.is_dir():
        print("Invalid folder path.")
        return

    print("\nScanning folder...")

    file_list = find_relevant_files(folder)

    print(f"Found {len(file_list)} supported files.")

    if file_list:
        use_ai = input(
            "Would you like to use AI document analysis? (y/n): "
        ).strip().lower()

        if use_ai in ("y", "yes"):
            analyze_files(file_list)

    category_counts, category_sizes = calculate_statistics(file_list)

    display_summary(category_counts, category_sizes)

    save_report(file_list)

    create_chart(category_counts)


if __name__ == "__main__":
    main()
