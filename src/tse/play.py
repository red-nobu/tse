from datasets import Audio, load_dataset

# 1. Stream the validation split without decoding audio
fleurs = load_dataset("google/fleurs", "en_us", split="validation", streaming=True)
fleurs = fleurs.cast_column("audio", Audio(decode=False))

# 2. Filter for your target file
target_file = "16807981165307472350.wav"
filtered = fleurs.filter(lambda x: x["path"].endswith(target_file))
sample = next(iter(filtered))

# 3. Save the raw WAV bytes to your folder
with open(target_file, "wb") as f:
    f.write(sample["audio"]["bytes"])

print(f"Downloaded {target_file}")
print("Transcription:", sample["transcription"])