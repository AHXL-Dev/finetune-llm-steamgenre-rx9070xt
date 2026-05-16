from unsloth import FastLanguageModel # This is using Unsloth's model loader
import pandas as pd
from datasets import Dataset # we use this to convert a pandas dataframe to the correct HugginFace dataset format
from unsloth import to_sharegpt #We need this to convert to the GPT conversation format.
from unsloth import standardize_sharegpt # I think this just normalises the conversation formatting, it was recommended to use
from unsloth.chat_templates import get_chat_template # This is to get the right template for our model!
from trl import SFTTrainer # This is to do the actual supervised fine tuning training
from transformers import TrainingArguments # Used for the arguments in the SFT Trainer
from unsloth import is_bfloat16_supported # ACtually I used this to check if my RX 9070XT supports bfloat16 (which it does)



import warnings
warnings.filterwarnings("ignore")
import logging
logging.disable(logging.WARNING)
import os
os.environ["ROCR_VISIBLE_DEVICES"] = "0" # I need this because I have an integrated GPU and hte discrete, 0 is my discrete.

MODEL_NAME = "/workspace/Meta-Llama-3.1-8B-Instruct"


max_seq_length = 2048 #this is the context length
dtype = None # Can set this higher potentially later
load_in_4bit = False # 4 bit quantization , weights converted to limited set of numbers. Lets test . Result Doesnt work with Rocm :(
load_in_8bit = True # 8 bit quantization, weights converted to limited set of numbers. Lets test
model,tokenizer = FastLanguageModel.from_pretrained(
    MODEL_NAME,
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
    load_in_8bit=load_in_8bit
)
print("model loaded")

r = 16
target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                  "gate_proj", "up_proj", "down_proj",]
lora_alpha = 32
lora_dropout = 0
bias = "none"
gradient_checkpointing = "unsloth"
random_state = 3407
use_rslora = False
loftq_config = None


model = FastLanguageModel.get_peft_model(
    model,
    r = r,                        # rank — higher = more capacity, more VRAM
    target_modules = target_modules,  # which modules to apply LoRA to
    lora_alpha = lora_alpha,               # scaling factor
    lora_dropout = lora_dropout,              # Unsloth recommended 0
    bias = bias,
    use_gradient_checkpointing = gradient_checkpointing,  # saves VRAM
    random_state = random_state,
    use_rslora = use_rslora,
    loftq_config = None,
)


df = pd.read_csv("steam_genres_clean.csv")
dataset = Dataset.from_pandas(df)

prompt = (
    "Classify this Steam game description into one or more genres. "
    "Only use these genres: Action, Adventure, Casual, Education, "
    "Massively Multiplayer, RPG, Racing, Simulation, Sports, Strategy.\n\n"
    "{short_description}"
)

dataset = to_sharegpt(
    dataset,
    merged_prompt = prompt,
    output_column_name = 'genres',
    conversation_extension = 1
)





dataset = standardize_sharegpt(dataset)  



tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3.1",  # use the template matching the llama model we are using.
)

def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(
        convo, tokenize=False, add_generation_prompt=False
    ) for convo in convos]
    return {"text": texts}


dataset = dataset.map(formatting_prompts_func, batched=True) 
dataset = dataset.shuffle(seed=42)



trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2, #if i increase this can use more VRAM , can help reduce overfitting. But will make process much slower
        gradient_accumulation_steps = 16, #can increase this to simulate larger batch size, this we should increase if necessary
        warmup_steps = 0.05,
        #max_steps = 60,
        num_train_epochs = 1, # if we enabled this would do a full pass over the dataset
        learning_rate = 2e-4, #we can reduce this to make the process slower and accuracy higher
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 50,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "cosine",
        seed = 3407,
        output_dir = "outputs_llama",
        average_tokens_across_devices = False,
        save_strategy = "steps",
        save_steps = 500,
        save_total_limit = 3,
    )

)



trainer_stats = trainer.train()
print(trainer_stats)

model.save_pretrained("/workspace/outputs_model_llama")
tokenizer.save_pretrained("/workspace/outputs_model_llama")
print("Model saved!")

