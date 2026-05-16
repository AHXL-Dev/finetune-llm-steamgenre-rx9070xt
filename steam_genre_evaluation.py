import os, torch, warnings, pandas as pd
warnings.filterwarnings('ignore')
os.environ['ROCR_VISIBLE_DEVICES'] = '0'
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
import logging
logging.disable(logging.WARNING)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name='/workspace/outputs_model_llama',
    max_seq_length=2048, dtype=None,
    load_in_4bit=False, load_in_8bit=True,
)
FastLanguageModel.for_inference(model)
tokenizer = get_chat_template(tokenizer, chat_template='llama-3.1')

full_df = pd.read_csv('/workspace/steam_genres.csv')
train_df = pd.read_csv('/workspace/steam_genres_clean.csv')
test_df = full_df[~full_df['short_description'].isin(train_df['short_description'])]
test_sample = test_df.sample(100, random_state=42) #just sampl;ing 100 for now to test

exact = 0
partial = 0
primary = 0

for _, row in test_sample.iterrows():
    desc = row['short_description']
    true_genres = set(g.strip() for g in row['genres'].split(',')) #so we get a set of genres for comparison regardless of order
    true_primary = row['genres'].split(',')[0].strip() #So we get the priamry genre (first one)
    messages = [{'role': 'user', 'content': 'Classify this Steam game description into one or more genres. Only use these genres: Action, Adventure, Casual, Education, Massively Multiplayer, RPG, Racing, Simulation, Sports, Strategy.\n\n' + desc}]
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt').to('cuda')
    with torch.no_grad():
        out = model.generate(inputs, max_new_tokens=32, do_sample=False, eos_token_id=tokenizer.eos_token_id)
    result = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True).strip()
    predicted = set(g.strip() for g in result.split(',')) # so we get a set of predicted genres for comparison regardless of order
    if predicted == true_genres:
        exact += 1 # if the genres in predicted match EXACTLY the genres in true_genres , regardless of order
    if true_genres.issubset(predicted) or predicted.issubset(true_genres):
        partial += 1 # if the genres in predicted are a subset of the genres in true_genres or vice versa, regardless of order
    if true_primary in predicted:
        primary += 1 # if the primary genre (first one in the list) is in the predicted genres, regardless of order

print(f'Exact match:   {exact}/100 = {exact}%')
print(f'Partial match: {partial}/100 = {partial}%')
print(f'Primary genre: {primary}/100 = {primary}%')