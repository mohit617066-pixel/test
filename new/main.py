

from transformers import MarianMTModel, MarianTokenizer
import torch


SUPPORTED_MODELS = {
    ("en", "hi"): "Helsinki-NLP/opus-mt-en-hi",
    ("hi", "en"): "Helsinki-NLP/opus-mt-hi-en",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("en", "it"): "Helsinki-NLP/opus-mt-en-it",
    ("it", "en"): "Helsinki-NLP/opus-mt-it-en",  
    ("bn", "en"): "Helsinki-NLP/opus-mt-bn-en",
}

def translate_text(text, src_lang="en", tgt_lang="hi"):
    """
    Translate text between languages using appropriate MarianMT model.
    """
    pair = (src_lang, tgt_lang)
    if pair not in SUPPORTED_MODELS:
        return f"❌ Sorry, translation from {src_lang} → {tgt_lang} not supported."

    model_name = SUPPORTED_MODELS[pair]

    tokenizer = MarianTokenizer.from_pretrained(model_name)
    model = MarianMTModel.from_pretrained(model_name)

  
    inputs = tokenizer(text, return_tensors="pt", padding=True)
    with torch.no_grad():
        translated = model.generate(**inputs, max_length=100)

  
    result = tokenizer.decode(translated[0], skip_special_tokens=True)
    return result

def translate_hi_to_fr(text):
    en_text = translate_text(text, "hi", "en")  # Step 1: Hindi -> English
    fr_text = translate_text(en_text, "en", "fr")  # Step 2: English -> French
    return fr_text

def show_supported_languages():
    print("\n🌐 Supported language pairs:")
    for (src, tgt) in SUPPORTED_MODELS.keys():
        print(f"  {src} → {tgt}")
    print("  hi → fr (via English) ")  
    print()

def main():
    print("🌍 AI Multi-Language Translator 🤖 (Powered by Hugging Face)")
    show_supported_languages()

    while True:
        src = input("Enter source language code (e.g., en, hi, fr, es): ").strip()
        tgt = input("Enter target language code (e.g., hi, en, fr, es): ").strip()
        text = input(f"Enter text in {src.upper()}: ")

        print("\nTranslating...")


        if src == "hi" and tgt == "fr":
            translation = translate_hi_to_fr(text)
        else:
            translation = translate_text(text, src, tgt)

        print(f"\n Translation ({src.upper()} → {tgt.upper()}): {translation}\n")

        again = input("Translate another? (y/n): ").lower()
        if again != "y":
            print("👋 Exiting translator. Goodbye!")
            break

if __name__ == "__main__":
    main()
