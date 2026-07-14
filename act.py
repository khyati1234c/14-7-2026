"""
AI Learning Activities
  1. Reinforcement Learning Simulation — rate and give feedback to improve responses
  2. Role-Based Prompts — same topic explained by teacher vs expert

Standalone single file — Groq primary, HuggingFace automatic fallback.

INSTALL:
    pip install openai huggingface-hub python-dotenv

GET FREE KEYS:
    Groq → https://console.groq.com
    HF   → https://huggingface.co/settings/tokens

.env file:
    GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
    HF_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx
"""
import os
import sys

# ── Dependency Check ─────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    from openai import OpenAI
    from huggingface_hub import InferenceClient
except ImportError as e:
    print(f"❌ Missing: {e.name}")
    print("   Run: pip install openai huggingface-hub python-dotenv")
    sys.exit(1)

# ── Load API Keys ────────────────────────────────────────────────
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
HF_API_KEY   = os.getenv("HF_API_KEY", "")
GROQ_URL     = "https://api.groq.com/openai/v1"

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "mixtral-8x7b-32768",
]
HF_MODELS = [
    "Qwen/Qwen2.5-72B-Instruct:nebius",
    "Qwen/Qwen2.5-32B-Instruct:together",
    "mistralai/Mixtral-8x7B-Instruct-v0.1:together",
]
RATE_LIMIT_SIGNALS = [
    "rate_limit", "rate limit", "429",
    "too many requests", "quota", "exceeded",
]


# ── LLM Providers ────────────────────────────────────────────────
def _generate_hf(prompt: str, temperature: float, max_tokens: int) -> str:
    """HuggingFace fallback — called when Groq hits rate limit or fails."""
    if not HF_API_KEY:
        return (
            "❌ HF_API_KEY not found — cannot fall back to HuggingFace.\n"
            "   Add to .env: HF_API_KEY=hf_xxxxxxxxxxxxxxxxxxxx"
        )
    last_err = None
    for model in HF_MODELS:
        try:
            provider = model.split(":")[-1] if ":" in model else "auto"
            model_id = model.split(":")[0]
            print(f"  → [HF] Trying: {model}")
            client = InferenceClient(provider=provider, api_key=HF_API_KEY)
            r = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print(f"  ✅ [HF] Success with {model}")
            return r.choices[0].message.content
        except Exception as e:
            print(f"  ✗ [HF] {model} failed: {e}")
            last_err = e
    return f"❌ All HuggingFace models failed. Last: {last_err}"


def _is_rate_limit(e: Exception) -> bool:
    return any(s in str(e).lower() for s in RATE_LIMIT_SIGNALS)


def generate_response(prompt: str, temperature: float = 0.3, max_tokens: int = 512) -> str:
    """
    Send prompt to Groq. On rate limit or total failure → falls back to HuggingFace.
    """
    if not GROQ_API_KEY:
        print("⚠️  No GROQ_API_KEY — using HuggingFace...")
        return _generate_hf(prompt, temperature, max_tokens)

    client   = OpenAI(api_key=GROQ_API_KEY, base_url=GROQ_URL)
    last_err = None

    for model in GROQ_MODELS:
        try:
            print(f"  → [Groq] Trying: {model}")
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            print(f"  ✅ [Groq] Success with {model}")
            return r.choices[0].message.content
        except Exception as e:
            last_err = e
            if _is_rate_limit(e):
                print("  ⚠️  [Groq] Rate limit — switching to HuggingFace...")
                return _generate_hf(prompt, temperature, max_tokens)
            print(f"  ✗ [Groq] {model} failed: {e}")

    print("  🔄 All Groq models failed — falling back to HuggingFace...")
    return _generate_hf(prompt, temperature, max_tokens)


# ── Helpers ──────────────────────────────────────────────────────
def section(title: str):
    print("\n" + "=" * 55)
    print(f"  {title}")
    print("=" * 55)


def divider(label: str = ""):
    print("─" * 55)
    if label:
        print(f"  {label}")
        print("─" * 55)


def get_rating() -> int:
    """Prompt for a 1-5 rating with validation."""
    while True:
        try:
            r = int(input("Rate the response (1 = bad, 5 = good): ").strip())
            if 1 <= r <= 5:
                return r
            print("❌ Enter a number between 1 and 5.")
        except ValueError:
            print("❌ Invalid — enter a number.")


# ── Activity 1 — Reinforcement Learning Simulation ───────────────
def reinforcement_learning_activity():
    """
    Simulates RLHF (Reinforcement Learning from Human Feedback).

    Real RLHF (used in ChatGPT, Llama, etc.) works like this:
      1. Model generates a response
      2. Human rates it (reward signal)
      3. A reward model learns what humans prefer
      4. The LLM is fine-tuned to maximize the reward score

    This activity simulates steps 1-2 manually.
    Step 3-4 (actual weight updates) would need PyTorch + a reward model.
    The "improved response" here simulates what the model WOULD produce
    if it had been fine-tuned on your feedback.
    """
    section("ACTIVITY 1 — Reinforcement Learning Simulation")
    print("""
How this works:
  Step 1 — AI generates an initial response to your prompt
  Step 2 — You rate it (1-5) and give feedback
  Step 3 — AI regenerates using your feedback as context
  Step 4 — Compare initial vs improved response

This simulates RLHF (Reinforcement Learning from Human Feedback)
the technique used to train ChatGPT, Llama, Gemini, and others.
""")

    while True:
        prompt = input("❓ Enter a prompt (or 'stop' to go back):\n> ").strip()
        if prompt.lower() in ("stop", "quit", "q"):
            break
        if not prompt:
            print("⚠️  Empty prompt — try again.")
            continue

        # Step 1 — Initial response
        print("\n📤 Generating initial response...")
        divider()
        initial = generate_response(prompt, temperature=0.3, max_tokens=512)
        print(f"\n🤖 Initial Response:\n{initial}")
        divider()

        # Step 2 — Human rating
        print()
        rating  = get_rating()
        stars   = "⭐" * rating
        print(f"  You rated: {stars} ({rating}/5)")

        feedback = input("💬 Provide feedback for improvement:\n> ").strip()
        if not feedback:
            feedback = "Make it more detailed and clear."

        # Step 3 — Improved response using feedback as context
        improved_prompt = (
            f"Original prompt: {prompt}\n\n"
            f"Your previous response was rated {rating}/5.\n"
            f"Human feedback: {feedback}\n\n"
            f"Now generate an improved response that addresses this feedback."
        )
        print("\n📤 Regenerating with your feedback...")
        divider()
        improved = generate_response(improved_prompt, temperature=0.3, max_tokens=512)
        print(f"\n🤖 Improved Response:\n{improved}")
        divider()

        # Step 4 — Reflection
        print("""
📊 Reflection:
  1. Did the improved response address your feedback?
  2. In real RLHF, thousands of these ratings are collected to
     train a reward model that scores responses automatically.
  3. The LLM is then fine-tuned (PPO algorithm) to maximize
     the reward score — that's how ChatGPT was aligned.

RAG CONNECTION:
  In a clinical RAG system, RLHF-style feedback can be used to
  rank retrieved chunks — chunks from responses rated highly
  get boosted in future retrievals.
""")

        again = input("🔁 Try another prompt? (yes/no): ").strip().lower()
        if again not in ("yes", "y"):
            break


# ── Activity 2 — Role-Based Prompts ─────────────────────────────
def role_based_prompt_activity():
    """
    Demonstrates how adding a role to a prompt changes the
    style, depth, and audience of the LLM's response.

    In clinical RAG:
      "You are a radiologist"  → technical, precise terminology
      "You are a GP"           → balanced clinical + patient-friendly
      "You are a patient educator" → plain language, no jargon
    """
    section("ACTIVITY 2 — Role-Based Prompts")
    print("""
How this works:
  Same topic — two different roles given to the model.
  The role prefix changes WHO the model pretends to be,
  which changes tone, vocabulary, and depth of response.

  "You are a teacher"  → simple, analogies, step-by-step
  "You are an expert"  → technical, precise, assumes knowledge
""")

    while True:
        category = input("📚 Enter a category (e.g., medicine, AI, history):\n> ").strip()
        if category.lower() in ("stop", "quit", "q"):
            break
        if not category:
            print("⚠️  Empty — try again.")
            continue

        topic = input(f"🔍 Enter a specific {category} topic:\n> ").strip()
        if topic.lower() in ("stop", "quit", "q"):
            break
        if not topic:
            print("⚠️  Empty — try again.")
            continue

        # Build role-based prompts
        teacher_prompt = (
            f"You are a teacher explaining to a student with no background in {category}. "
            f"Explain '{topic}' in simple terms using analogies and plain language. "
            f"Keep it concise — 3 to 4 sentences."
        )
        expert_prompt = (
            f"You are a domain expert in {category}. "
            f"Explain '{topic}' in a detailed, technical manner for a specialist audience. "
            f"Use precise terminology and include key mechanisms or principles."
        )

        # Teacher response
        divider("TEACHER'S PERSPECTIVE — Simple, accessible")
        print(f"Prompt: {teacher_prompt}\n")
        print(generate_response(teacher_prompt, temperature=0.3, max_tokens=512))

        # Expert response
        divider("EXPERT'S PERSPECTIVE — Technical, detailed")
        print(f"Prompt: {expert_prompt}\n")
        print(generate_response(expert_prompt, temperature=0.3, max_tokens=512))

        divider()
        print(f"""
📊 Reflection:
  Topic: '{topic}' in {category}

  Teacher role → simpler vocabulary, analogies, shorter sentences
  Expert role  → technical terms, deeper mechanisms, assumes knowledge

  Same model, same topic — role prefix alone changed the output.

RAG + CLINICAL NLP CONNECTION:
  In a clinical RAG system, the role prefix determines who the
  audience is for the retrieved content:

  "You are a radiologist. Summarize findings for a specialist."
  → dense, technical, structured report format

  "You are a patient educator. Explain these findings simply."
  → plain English, no jargon, reassuring tone

  The retrieved context (chunks) stays the same —
  only the role changes how the model presents it.
""")

        again = input("🔁 Try another topic? (yes/no): ").strip().lower()
        if again not in ("yes", "y"):
            break


# ── Main Menu ────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  🧠  AI Learning Activities")
    print("  Reinforcement Learning | Role-Based Prompts")
    print("=" * 55)
    print(f"""
  Provider: Groq → HuggingFace fallback
  Groq key : {GROQ_API_KEY[:8] + '...' if GROQ_API_KEY else '❌ missing'}
  HF key   : {HF_API_KEY[:8]   + '...' if HF_API_KEY   else '❌ missing'}
""")

    if not GROQ_API_KEY and not HF_API_KEY:
        print("❌ No API keys found. Add to .env:")
        print("   GROQ_API_KEY=gsk_...  → https://console.groq.com")
        print("   HF_API_KEY=hf_...    → https://huggingface.co/settings/tokens")
        sys.exit(1)

    while True:
        section("MAIN MENU")
        print("  1.  Reinforcement Learning Simulation")
        print("  2.  Role-Based Prompts")
        print("  3.  Exit")

        choice = input("\n> ").strip()

        if choice == "1":
            reinforcement_learning_activity()
        elif choice == "2":
            role_based_prompt_activity()
        elif choice in ("3", "stop", "quit", "q", "exit"):
            print("\n👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice — enter 1, 2, or 3.")


if __name__ == "__main__":
    main()


