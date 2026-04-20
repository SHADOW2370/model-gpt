import torch
from threading import Thread
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer,GenerationConfig,TextIteratorStreamer,AutoConfig
import gradio as gr
from typing import Generator
MODEL_NAME = "gpt2"
LOCAL_DIR = "./gpt2-large"
device="cpu"
#download model locally
def download_model():
    config=AutoConfig.from_pretrained(MODEL_NAME,trust_remote_code=True)
    config.use_cache=False
    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(MODEL_NAME,trust_remote_code=True)
    model.save_pretrained(LOCAL_DIR)
    tokenizer.save_pretrained(LOCAL_DIR)
    print("Model downloaded and saved locally.")
download_model()
#load model
system_prompt='Vous etes une assistante ia generatrice de texte. Vous etees precise dans vos reponse. Vous ne vous eloignez pas du sujet. Vous ne faite pas de repetition '
def load_model():
    print("Loading model from local storage...")
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_DIR)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_DIR).to(device)
    return model, tokenizer
model,tokenizer=load_model()
tokenizer.chat_template='<|Users|>{}<|gpt2|>{}'
# chat history*
history={"role":"system","content":system_prompt}
def generate_response(message, system_prompt=""):
    # Ajoute un pad token si nécessaire
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenisation
    inputs = tokenizer(message, return_tensors="pt", truncation=True, max_length=1024 - 200, padding=True)

    # Générer l'attention mask si non généré
    input_ids = inputs['input_ids']
    attention_mask = inputs.get('attention_mask', None)
    if attention_mask is None:
        attention_mask = (input_ids != tokenizer.pad_token_id).__bool__()

    # Paramètres de génération
    generation_kwargs = {
        "input_ids": input_ids, 
        "attention_mask": attention_mask, 
        "max_new_tokens": 200, 
        "temperature": 0.7, 
        "top_p": 0.9, 
        "early_stopping":True,
        "pad_token_id": tokenizer.pad_token_id,  # Utilise le pad_token_id
        "do_sample": True,
        "no_repeat_ngram_size":1, 
    }

    # Création du streamer pour le streaming
    streamer = TextIteratorStreamer(tokenizer)

    # Générer le texte en streaming
    generation_thread = Thread(target=model.generate, kwargs={**generation_kwargs, "streamer": streamer})
    generation_thread.start()

    return streamer

# Fonction pour gérer les messages dans Gradio et générer les réponses
def chatbot_response(message, system_message=""):
    streamer = generate_response(message, system_message)

    # Retourne la réponse générée en streaming
    response = ""
    for token in streamer:
        response += token
        yield response
demo=gr.ChatInterface(chatbot_response,type="messages")
demo.launch()