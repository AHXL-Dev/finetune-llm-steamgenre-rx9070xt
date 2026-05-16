# Fine Tuning Steam Games Dataset

## Introduction

This is my first attempt at fine-tuning a Large Language Model.

I did this all on bare metal, here are my computer specs:

- Fedora Linux 44
- Linux Kernel 7.0.4
- KDE Plasma 6.6.4
- AMD Ryzen 7 7700 @ 5.39 GHZ
- GPU 1: AMD Radeon RX 9070 XT
- GPU 2: AMD Raphael (integrated graphics)
- 64 GB RAM

The purpose of this project was to be able to describe any game with a short description and for the model to be able to suggest multiple genres as accurately as possible.

&nbsp;

* * *

## Variables Used

### Genre (Predictor)

These are the official Steam store genres, selected by the developer when submitting their game through Steamworks. Therefore the developer COULD suggest MULTIPLE genres to ensure their game appears in multiple categories. This is just something I only realised AFTER THE FACT. My mistake was that I really didn't do enough research into the dataset and critically think about biases in it. Although I did only 1 epoch, this could be why the accuracy was not great.

But hey, its my first fine tuning of a model, so I will learn for the next one :)

### Short Description (Variable)

This is a short description of the game. The problem with this variable is that for some games the description is great and we can get a good understanding of the game... for others not so much.

*e.g. Rogue Trader Warhammer 40k (a game I am playing right now :D)*

*"Made in a close partnership with Games Workshop, Warhammer 40,000: Rogue Trader is a story-rich classical RPG from Owlcat Games, developers of the critically acclaimed game, Pathfinder: Wrath of the Righteous."*

This is not a great description at all as it doesn't really tell us anything about the game.

*e.g. Path of Exile 2*

*"Path of Exile 2 is a next generation Action RPG from Grinding Gear Games, featuring co-op for up to six players. Set years after the original Path of Exile, you will return to the dark world of Wraeclast and seek to end the corruption that is spreading."*

So you can see the variability in the short descriptions. In hindsight I could have used a combination of the long description (About This Game) and the short description.

* * *

## Packages Used

- **Huggingface datasets**
    - FronkonGames steam-games-dataset (https://github.com/FronkonGames/Steam-Games-Scraper)
    - JSON extract from the Steam Web API
- **Unsloth**
- **Pandas**

&nbsp;

## How I Got My 9070 XT Running Local LLM

## *Please don't just blindly follow these steps without understanding what you're actually doing. I may have also missed some steps along the way — but here goes!*

### Pull the ROCm Ubuntu Docker image

bash

```bash
docker pull rocm/dev-ubuntu-24.04:7.2.2-complete
```

This pulls an Ubuntu 24.04 image with ROCm 7.2.2 pre-installed (which was the latest version at the time I did this).

### Create the Docker container

bash

```bash
docker run -it \
    --cap-add=SYS_PTRACE \
    --ipc=host \
    --privileged=true \
    --shm-size=128GB \
    --network=host \
    --device=/dev/kfd \
    --device=/dev/dri \
    --group-add video \
    -v /workspace:/workspace \
    --name unsloth-training \
    rocm/dev-ubuntu-24.04:7.2.2-complete
```

This creates a Docker container named `unsloth-training` and it accesses the GPU with  `/dev/kfd` and `/dev/dri`. The `/workspace` directory is mounted so files persist outside the container.

### Start the container

bash

```bash
docker start -ai unsloth-training
```

### Install Unsloth inside the container

Make sure you run this **inside the Docker container**, not on your host machine!!

bash

```bash
curl -fsSL https://unsloth.ai/install.sh | sh
```

This is awesome as it automatically grabs all the necessary packages, installs ROCm-optimised PyTorch, and sets up a virtual environment for you. Much easier than doing it manually!

* * *

## Challenges Running on RX Radeon 9070 XT

- Although Fedora 44 does come with ROCm drivers, I chose to run this inside a Docker container using Ubuntu
- I needed to ensure that Docker utilises my discrete Radeon 9070 XT and not the integrated Raphael GPU, this was done by setting:

```python
os.environ["ROCR_VISIBLE_DEVICES"] = "0"
```

**`- average_tokens_across_devices=False`** — had to add this to `TrainingArguments` to fix a bug caused by ROCm detecting multiple GPU devices.

* * *

## How My Experiments Went

#### 1st Run: Qwen 2.5 7B Base Model

The first results were extremely poor but I only ran it on a small sample of the data. I controlled this using `max_steps = 60` which stops training after 60 gradient update steps regardless of how much data is left. This was the first run, so i just wanted to test stuff really...

#### 2nd Run: Qwen 2.5 7B Base Model

Instead of using `max_steps = 60`, I used 1 training epoch which does 1 full pass over the dataset. I sampled 25,000 rows from the full dataset.

#### 3rd Run: Qwen 2.5 7B Base Model

I realised that the dataset was heavily imbalanced towards Casual, Action and Adventure genres. I fixed this by capping overrepresented genres at 5,000 examples and oversampling underrepresented ones to at least 2,000.

#### 4th Run: Qwen 2.5 7B Base Model

Training completed fine, but during inference I found the model was outputting basically all the genres I gave it to choose from and not stopping. After some investigation I realised this was happening at the inference stage, not during training.

#### 5th Run: Llama 3.1 8B Instruct

After some research I understood that the Base Model, while it does have special tokens like `<|im_start|>` and `<|im_end|>` ... hasn't gone through Supervised Fine Tuning on conversational data, so it may not know the meaning of those tokens.

I should have used an Instruct model from the start since I was doing a classification task using a chat template. I switched to Llama 3.1 8B Instruct which has these tokens properly trained and the results were significantly better.

**Sample test descriptions:**

```
('Strategy', 'Build your own medieval kingdom, manage resources, train armies, and wage war against rival lords.')
('Action',   'Run and shoot your way through hordes of zombies in this fast-paced first-person shooter.')
('Casual',   'Match colorful gems in this relaxing puzzle game. Complete hundreds of levels.')
('Racing',   'Hit the track in over 50 licensed supercars across iconic real-world circuits.')
('RPG',      'Create your hero, explore dungeons, collect legendary loot and level up in this fantasy RPG.')
```

**Results:**

```
Expected: Strategy    Got: Simulation, Strategy
Expected: Action      Got: Action
Expected: Casual      Got: Casual
Expected: Racing      Got: Racing, Simulation, Sports
Expected: RPG         Got: RPG
```

Pretty good, but these were AI generated test sentences so I wanted to do some proper evaluations!

## Evaluations

I sampled 100 rows from the full dataset that were NOT part of the training set.

### Metrics

| Metric | Description |
| --- | --- |
| **Exact match** | Predicted genres exactly match the true labels (order doesn't matter) |
| **Partial match** | At least one predicted genre matches the true labels |
| **Primary match** | The first true label appears anywhere in the prediction |

### Results

| Metric | Score |
| --- | --- |
| Exact match | **29%** |
| Partial match | **84%** |
| Primary genre | **63%** |

The results indicate the model wasn't predicting exactly, but there was at least one or more genres matching in 84% of cases. The primary genre match of 63% is also decent.

While I could potentially improve this by increasing training epochs, reducing the learning rate, or using more training data, I didnt htink it was worth it due to:

- **A.** The genres are specified by developers and could be assigned based on how many categories they want their game to appear in, rather than what truly describes the game
- **B.** The short descriptions vary a lot and some don't seem to even properly describe the game
- **C.** This was my first fine tune... I love gaming but don't feel a strong enough connection with this dataset for a specific real-world purpose. I'd rather take these lessons and apply them to something more meaningful next time :)
