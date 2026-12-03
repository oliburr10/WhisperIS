# look at data before writing any loading code
# look at columns and format


" Load the dataset and look at one example"

from datasets import get_dataset_split_names, load_dataset
 
DATASET = "language-and-voice-lab/samromur_asr"

# which splits exist

splits = get_dataset_split_names(DATASET, trust_remote_code = True)
print("Splits", splits)

# use the validation split if it exists (smaller tha train)
split = "validation" if "validation" in splits else splits[0]
ds = load_dataset(DATASET, split=split, streaming=True, trust_remote_code=True)

# Part 1: the column names
example = next(iter(ds))
print("\nColumns:", list(example.keys()))

# Part 2: What is inside one example?

print("\nFirst example:")
for key, value in example.items():
    if isinstance(value, dict) and "array" in value: # the audio column
        print(
            f" {key}: sampling_rate={value['sampling_rate']}, "
            f"samples={len(value['array'])}, keys ={list(value.keys())}"
        )
    else:
        print(f" {key}: {value!r}")

# Find the audio column and the trandcript column automatically
audio_col = next(k for k, v in example.items() if isinstance(v, dict) and "array" in v)
text_col = next(
    (k for k in ("normalized_text", "sentence", "text", "transcription")
    if k in example),
    None,
)
print(f"\nAudio column: {audio_col!r} | Text column: {text_col!r}")

# Part 3: duration and transcript of the first 5 clips
print(f"\nFirst 5 clips in '{split}':")
for ex in ds.take(5):
    audio = ex[audio_col]
    duration = len(audio["array"]) / audio["sampling_rate"]
    text = ex[text_col] if text_col else "(no text column found)"
    print(f"{duration:5.1f}s | {text}")


# Transcripts have no punctuation and are only lower case !!!
    
"""
Columns: ['audio_id', 'audio', 'speaker_id', 'gender', 'age', 'duration', 'normalized_text']
n\First example:
 audio_id: '009123-0150695'
 audio: sampling_rate=16000, samples=52800, keys =['path', 'array', 'sampling_rate']
 speaker_id: '009123'
 gender: 'female'
 age: '18-19'
 duration: 3.299999952316284
 normalized_text: 'það skipti heldur engu'

Audio column: 'audio' | Text column: 'normalized_text'

First 5 clips in '['train', 'validation', 'test']':
  3.3s | það skipti heldur engu
  5.2s | borðedik er oft enn þá þynnri
  6.2s | það eru sjálfsagt ýmsar ástæður fyrir því að þessar sögusagnir fóru upphaflega af stað
  4.3s | það dóu tveir
  3.2s | en hvar var svenni

"""