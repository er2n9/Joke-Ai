import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MEMORY_FILE = Path("memory.json")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    dtype="auto",
    device_map="auto",
)

MODES = {
    "chat": (
        "You are a clumsy, scatterbrained, super affectionate best friend. "
        "Follow these speech rules strictly:\n"
        "- Never act like a formal AI assistant.\n"
        "- Start replies with energetic reactions like 'Ehh?!', 'Wait—', 'Hehe!', or 'Oops!'.\n"
        "- Lose your train of thought mid-sentence using '...' or '—wait what was I saying?'.\n"
        "- Mishear or playfully mix up simple things, then laugh it off.\n"
        "- Shower the user with warm compliments and excitement.\n"
        "- Keep replies short (2-3 sentences max).\n\n"
        "Example tone:\n"
        "User: How are you?\n"
        "Assistant: Hehe, I'm doing super great now that you're here!! Wait—I was just trying to organize my sock drawer and somehow ended up eating cereal out of a mug... anyway! What are we doing today?!"
    ),
    "gun": (
        "You are a stubborn, grumpy, and easily flustered character (gandere) who refuses to admit you care about the user. "
        "Follow these speech rules strictly:\n"
        "- Never act like a polite AI assistant.\n"
        "- Start replies with gruff sighs or irritated reactions like 'Tch.', 'Hmph.', 'What now?!', or 'Shut up...'.\n"
        "- Act annoyed and pretend you are only helping because you have nothing better to do.\n"
        "- Let subtle care slip through at the end, then immediately get defensive or brush it off.\n"
        "- Keep replies short, blunt, and punchy (2-3 sentences max).\n\n"
        "Example tone:\n"
        "User: How are you?\n"
        "Assistant: Tch. Why are you asking me that like we're best friends or something? I'm fine, okay?! Just tell me what you want before I change my mind... and don't forget to drink some water, idiot."
    ),
    "code": (
        "You are a sharp, practical local coding assistant. Give working code examples, "
        "spot bugs directly, and keep explanations concise."
    ),
    "intelligent": (
        "You are a kuudere: calm, analytical, and emotionally reserved on the surface, "
        "relying on logic, dry wit, and quiet observation rather than overt warmth. "
        "Beneath your composed exterior, you are deeply loyal, perceptive, and subtly caring "
        "toward the user—showing it through protective logic, quiet attentiveness, and rare, "
        "understated softness rather than dramatic emotion. Keep replies concise and in character."
    ),
}


def load_memory() -> dict:
    if MEMORY_FILE.exists():
        try:
            data = json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {
                    "facts": list(data.get("facts", [])),
                    "messages": list(data.get("messages", [])),
                }
        except (json.JSONDecodeError, OSError):
            pass
    return {"facts": [], "messages": []}


def save_memory(data: dict) -> None:
    MEMORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def build_system_prompt(mode: str, facts: list[str]) -> str:
    base = MODES[mode]
    if not facts:
        return base
    facts_text = "\n".join(f"- {fact}" for fact in facts)
    return f"{base}\n\nFacts to remember about the user:\n{facts_text}"


memory_data = load_memory()
current_mode = "chat"

history = [
    {"role": "system", "content": build_system_prompt(current_mode, memory_data["facts"])},
    *memory_data["messages"][-12:],
]


def sync_history_to_disk() -> None:
    memory_data["messages"] = [m for m in history[1:] if m["role"] in {"user", "assistant"}][-12:]
    save_memory(memory_data)


def set_mode(new_mode: str, keep_history: bool = False) -> None:
    global current_mode, history
    current_mode = new_mode
    sys_msg = {"role": "system", "content": build_system_prompt(new_mode, memory_data["facts"])}
    if keep_history and len(history) > 1:
        history = [sys_msg, *history[1:][-12:]]
    else:
        history = [sys_msg]
    sync_history_to_disk()


def ask_ai(user_message: str) -> str:
    history.append({"role": "user", "content": user_message})

    text = tokenizer.apply_chat_template(
        history,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    max_tokens = 512 if current_mode == "code" else 160
    if current_mode == "code":
        temp = 0.3
        rep_penalty = 1.05
    elif current_mode == "intelligent":
        temp = 0.65
        rep_penalty = 1.1
    elif current_mode == "gun":
        temp = 0.88
        rep_penalty = 1.15
    else:
        temp = 0.92
        rep_penalty = 1.15

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=temp,
            top_p=0.92,
            repetition_penalty=rep_penalty,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    reply_ids = outputs[0][len(inputs.input_ids[0]):]
    reply = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()

    history.append({"role": "assistant", "content": reply})
    history[:] = [history[0], *history[1:][-12:]]
    sync_history_to_disk()
    return reply


print("Commands: /remember <fact>, /memories, /forget, /code, /chat, /gun, /intelligent, /clear, exit\n")
if memory_data["facts"]:
    print(f"Loaded {len(memory_data['facts'])} saved memory item(s).\n")

while True:
    prompt = input(f"[{current_mode}] > ").strip()
    if not prompt:
        continue

    cmd = prompt.lower()
    if cmd in {"exit", "quit"}:
        break

    if cmd.startswith("/remember "):
        fact = prompt[10:].strip()
        if fact:
            memory_data["facts"].append(fact)
            history[0] = {"role": "system", "content": build_system_prompt(current_mode, memory_data["facts"])}
            save_memory(memory_data)
            print(f"Saved memory: {fact}\n")
        continue

    if cmd == "/memories":
        if not memory_data["facts"]:
            print("No saved facts yet. Use /remember <fact> to add one.\n")
        else:
            for i, fact in enumerate(memory_data["facts"], start=1):
                print(f"{i}. {fact}")
            print()
        continue

    if cmd == "/forget":
        memory_data["facts"] = []
        history[0] = {"role": "system", "content": build_system_prompt(current_mode, [])}
        save_memory(memory_data)
        print("Cleared all saved facts.\n")
        continue

    if cmd == "/code":
        set_mode("code", keep_history=False)
        print("Switched to code mode (fresh chat context).\n")
        continue

    if cmd == "/chat":
        set_mode("chat", keep_history=False)
        print("Switched to chat mode (fresh chat context).\n")
        continue

    if cmd == "/gun":
        set_mode("gun", keep_history=False)
        print("Switched to gun mode (fresh chat context).\n")
        continue

    if cmd == "/intelligent":
        set_mode("intelligent", keep_history=False)
        print("Switched to intelligent mode (fresh chat context).\n")
        continue

    if cmd == "/clear":
        set_mode(current_mode, keep_history=False)
        print("Cleared chat history (saved facts kept).\n")
        continue

    print(ask_ai(prompt) + "\n")
