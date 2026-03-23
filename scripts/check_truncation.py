"""Check how much of the concat_prompt gets truncated at 226 tokens."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="tokenizer",
    token=os.getenv("HF_TOKEN"),
)

concat_prompt = (
    "A rock and a feather are suspended in a clear blue sky.. Then "
    "A large grey rock is falling, positioned in the upper left of the clear blue sky. "
    "A white feather is falling and drifting slightly to the right, positioned in the upper right of the clear blue sky.. Then "
    "A large grey rock is falling rapidly, positioned in the lower left of a clear blue sky. "
    "A white feather is falling slowly and drifting further to the right, positioned in the upper right of the clear blue sky.. Then "
    "A large grey rock is impacting the ground, creating a small cloud of dust. "
    "The rock is positioned on the ground at the bottom left of the frame. "
    "A white feather is falling slowly, positioned in the mid-right of the clear blue sky above the horizon.. Then "
    "A white feather is resting softly on the dry ground, positioned in the middle of the frame. "
    "The large grey rock is resting on the ground in the lower left of the frame, partially obscured by a small cloud of settled dust.."
)

simple_prompt = "A rock and a feather falling from the sky"

tokens_concat = tokenizer(concat_prompt, return_tensors="pt")
tokens_simple = tokenizer(simple_prompt, return_tensors="pt")

print(f"Simple prompt tokens: {tokens_simple.input_ids.shape[1]}")
print(f"Concat prompt tokens: {tokens_concat.input_ids.shape[1]}")
print(f"Max length allowed:   226")
print()

truncated = tokenizer(concat_prompt, max_length=226, truncation=True, return_tensors="pt")
decoded = tokenizer.decode(truncated.input_ids[0], skip_special_tokens=True)
print(f"After truncation to 226 tokens:")
print(decoded)
print()
lost = len(concat_prompt) - len(decoded)
print(f"--- STATS ---")
print(f"Total chars: {len(concat_prompt)}, Visible: {len(decoded)}, Lost: {lost} ({lost/len(concat_prompt)*100:.0f}%)")
