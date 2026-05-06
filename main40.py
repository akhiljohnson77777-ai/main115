import requests
from config import HF_API_KEY

model = "sentence-transformers/all-MiniLM-L6-v2"
url = f"https://router.huggingface.co/hf-inference/models/{model}"
headers = {"Authorization": f"Bearer {HF_API_KEY}"}

pairs = [
    ("Plants make food using sunlight, water, and carbon dioxide.",
     "Plants create their own food with light, water and CO2."),
    ("The water cycle includes evaporation, condensation, and precipitation.",
     "Water evaporates, forms clouds, and then falls as rain."),
    ("A fraction shows a part of a whole, like 1/2 of a pizza.",
     "Fractions represent pieces of something, like half a pizza."),
    ("Python lists can store many values in one variable.",
     "A list in Python keeps multiple items together in one place."),
    ("Rome is the capital of Italy and it has many ancient buildings.",
     "Italy's capital is Rome, famous for old historical monuments."),
    ("I love summer because I can play outside for longer.",
     "Summer is my favorite since I get extra time to play outdoors.")
]


def get_similarity(t1, t2):
    data = {
        "inputs": {
            "source_sentence": t1,
            "sentences": [t2]
        }
    }

    try:
        res = requests.post(url, headers=headers, json=data, timeout=30)

        if res.status_code != 200:
            print("API problem:", res.status_code)
            return 0

        out = res.json()

        if isinstance(out, dict):
            print("Error:", out.get("error", "unknown"))
            return 0

        return float(out[0])

    except:
        print("Something went wrong while checking similarity")
        return 0


def make_bar(score):
    filled = int(score * 10)
    return "█" * filled + "░" * (10 - filled)


def check_label(score, limit):
    if score >= limit:
        return "⚠️ too similar"
    elif score >= limit - 0.15:
        return "🤔 kinda similar"
    else:
        return "✅ different"


def main():
    print("Simple Similarity Checker\n")

    limit = 0.8
    print(f"If score >= {limit}, we flag it as similar\n")

    while True:
        print("Options: demo / custom / exit")
        choice = input(">> ").strip().lower()

        if choice == "exit":
            print("bye 👋")
            break

        elif choice == "demo":
            for i in range(5):
                a, b = pairs[i]
                s = get_similarity(a, b)
                percent = round(s * 100, 1)

                print(f"\n{i+1})")
                print("A:", a)
                print("B:", b)
                print(f"Score: {percent}% [{make_bar(s)}] {check_label(s, limit)}")

        elif choice == "custom":
            t1 = input("\nAnswer 1: ").strip()
            t2 = input("Answer 2: ").strip()

            if not t1 or not t2:
                print("type both answers\n")
                continue

            s = get_similarity(t1, t2)
            percent = round(s * 100, 1)

            print(f"\nScore: {percent}% [{make_bar(s)}] {check_label(s, limit)}\n")

        else:
            print("just type demo, custom or exit\n")


if __name__ == "__main__":
    main()