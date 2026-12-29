from pathlib import Path

from peft import PeftModel
import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

st.set_page_config(page_title="D&G PROJECT MCQ SOLVER", layout="centered")

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_DIR = Path(__file__).resolve().parent / "models" / "final-models" / "qwen-4b"
LABELS = ["Option A", "Option B", "Option C", "Option D", "Option E"]
OPTION_LETTERS = ["A", "B", "C", "D", "E"]


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_DIR))
    use_cuda = torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=dtype,
        device_map="auto" if use_cuda else None,
    )
    model = PeftModel.from_pretrained(base_model, str(ADAPTER_DIR))
    if not use_cuda:
        model = model.to("cpu")
    model.eval()
    return tokenizer, model


def build_prompt(question: str, options: list[str], tokenizer) -> str:
    formatted_options = "\n".join(
        f"{letter}. {opt}" for letter, opt in zip(OPTION_LETTERS, options)
    )
    messages = [
        {
            "role": "user",
            "content": f"{question}\n{formatted_options}\nAnswer only with one letter.",
        }
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


st.title("MCQ SOLVER")
st.write("Enter a question and its 5 options. The model will predict the correct answer.")

SAMPLE_QUESTION = "Determine the correct option: What is the term used in astrophysics to describe light-matter interactions resulting in energy shifts in the radiation field?"
SAMPLE_OPTIONS = ["Blueshifting", "Redshifting", "Reddening", "Whitening", "Yellowing"]

if st.button("Load Sample Question"):
    st.session_state["question_input"] = SAMPLE_QUESTION
    st.session_state["opt_a_input"] = SAMPLE_OPTIONS[0]
    st.session_state["opt_b_input"] = SAMPLE_OPTIONS[1]
    st.session_state["opt_c_input"] = SAMPLE_OPTIONS[2]
    st.session_state["opt_d_input"] = SAMPLE_OPTIONS[3]
    st.session_state["opt_e_input"] = SAMPLE_OPTIONS[4]
    st.rerun()

question = st.text_area("Question", height=100, key="question_input")

st.subheader("Options")
opt_a = st.text_input("Option A", key="opt_a_input")
opt_b = st.text_input("Option B", key="opt_b_input")
opt_c = st.text_input("Option C", key="opt_c_input")
opt_d = st.text_input("Option D", key="opt_d_input")
opt_e = st.text_input("Option E", key="opt_e_input")

options = [opt_a, opt_b, opt_c, opt_d, opt_e]

tokenizer, model = load_model()
if st.button("Solve"):
    if question.strip() == "" or any(opt.strip() == "" for opt in options):
        st.warning("Please fill in the question and all 5 options.")
    else:
        prompt = build_prompt(question.strip(), [opt.strip() for opt in options], tokenizer)
        device = next(model.parameters()).device
        encoded = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(device)
        letter_ids = [
            tokenizer(letter, add_special_tokens=False)["input_ids"][0]
            for letter in OPTION_LETTERS
        ]
        with torch.no_grad():
            outputs = model(**encoded)
            option_logits = outputs.logits[0, -1, letter_ids].float()
            probs = torch.softmax(option_logits, dim=-1)
            top3_probs, top3_indices = torch.topk(probs, k=min(3, probs.shape[0]))
            top3_results = [
                (LABELS[idx] if idx < len(LABELS) else f"Class {idx}", prob)
                for idx, prob in zip(top3_indices.tolist(), top3_probs.tolist())
            ]
            predicted_label, conf = top3_results[0]

        st.write("Best Model Used : Qwen2.5-3B-Instruct + QLoRA Adapter (`models/final-models/qwen-4b`)")
        st.success(f"**Predicted Correct Answer:** {predicted_label} \n**Confidence:** {conf:.2%}")
        st.subheader("Top 3 Predictions")
        for i, (label, confidence) in enumerate(top3_results, start=1):
            st.write(f"{i}. **{label}** — {confidence:.2%}")
            st.progress(confidence)
