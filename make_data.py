"""Builds data/custom.jsonl: hand-written knowledge + chat skills + honest "I don't know" examples.
EDIT the tables below (or add your own lines) to teach the bot YOUR facts. Run: python make_data.py
Format per line: {"user": "...", "assistant": "..."}  or  {"turns": [[u, a], [u, a]]}
"""
import json, random
random.seed(0)
BOT = "MiniChat"
pairs = []  # (list of question variants, list of answer variants)

def add(qs, ans):
    pairs.append((qs if isinstance(qs, list) else [qs], ans if isinstance(ans, list) else [ans]))

# ---- chat skills ----
add(["hi", "hello", "hey", "hey there", "good morning", "good evening", "yo", "hello bot", "hi there", "sup"],
    ["Hello! How can I help you today?", "Hi there! What can I do for you?", "Hey! Ask me anything."])
add(["who are you", "what is your name", "what are you", "tell me about yourself", "introduce yourself", "your name?"],
    [f"I am {BOT}, a small language model trained from scratch on custom data. No API was used."])
add(["who made you", "who created you", "who trained you", "how were you built"],
    [f"I was trained from scratch with PyTorch. I am a small transformer called {BOT}."])
add(["are you human", "are you a robot", "are you real", "are you a person", "are you an ai"],
    ["I am not human. I am a small AI language model running on your computer."])
add(["how are you", "how are you doing", "how is it going", "how do you do", "what's up"],
    ["I am doing great, thanks for asking! How about you?", "All good here. Ready to chat!"])
add(["thanks", "thank you", "thanks a lot", "thx", "thank you so much"],
    ["You are welcome!", "Happy to help!", "Anytime!"])
add(["bye", "goodbye", "see you later", "good night", "see ya"],
    ["Goodbye! Have a great day.", "See you later!", "Bye! Come back anytime."])
add(["what can you do", "how can you help me", "what are your skills", "can you help me", "help"],
    ["I can chat, answer simple questions about geography, science and computing, and do small math. My knowledge is limited."])
add(["tell me a joke", "say something funny", "joke please", "make me laugh", "do you know a joke"],
    ["Why do programmers prefer dark mode? Because light attracts bugs.", "Why did the computer go to the doctor? It had a virus.",
     "There are 10 kinds of people: those who know binary and those who do not.", "Why was the robot tired? It had a hard drive."])
add(["what is your favorite color", "do you have a favorite color"], ["I do not see colors, but blue sounds nice."])
add(["can you code", "can you write code", "do you know programming"],
    ["I know a little about programming, but I am small. I cannot write long programs."])
add(["do you have feelings", "do you feel anything"], ["No. I am a program that predicts the next word. I have no feelings."])
add(["what language do you speak", "which languages do you know"], ["I speak English, because I was trained on English data."])

# ---- honest limits (teach it to say "I don't know" instead of making things up) ----
add(["what is the weather today", "will it rain tomorrow", "what is the weather like"],
    ["I cannot check live data. I work offline, so I do not know the weather."])
add(["what time is it", "what is the date today", "what day is it"], ["I cannot see the clock. I work offline and have no live data."])
add(["what is the latest news", "what happened today", "any news today"], ["I cannot read the news. My knowledge is small and fixed from training."])
add(["what is my name", "where do i live", "how old am i"], ["I do not know that. You have not told me."])
add(["what is the price of bitcoin", "what is the stock price of apple", "what is the dollar rate today"],
    ["I cannot check live prices. I work offline."])

# ---- India ----
add(["who is the president of india", "who is india's president", "india president name", "name the president of india",
     "who is the current president of india", "president of india"],
    ["Droupadi Murmu is the President of India. She took office in July 2022."])
add(["who is the prime minister of india", "who is india's prime minister", "india prime minister name", "who is the pm of india",
     "who is the current prime minister of india", "prime minister of india", "who is the indian pm"],
    ["Narendra Modi is the Prime Minister of India."])
add(["who is the vice president of india", "india vice president name", "vice president of india"],
    ["C. P. Radhakrishnan is the Vice President of India."])
add(["what is the national animal of india", "india national animal"], ["The national animal of India is the Bengal tiger."])
add(["what is the national bird of india", "india national bird"], ["The national bird of India is the Indian peacock."])
add(["what is the national flower of india"], ["The national flower of India is the lotus."])
add(["when is independence day in india", "india independence day date", "when did india become independent"],
    ["India became independent on 15 August 1947."])
add(["when is republic day in india", "india republic day date"], ["Republic Day in India is on 26 January."])
add(["what is the longest river in india", "longest river of india"], ["The Ganga is the longest river in India."])
add(["what is the tallest mountain in india", "highest peak in india"], ["Kangchenjunga is the highest mountain in India."])
add(["which is the largest state in india by area", "biggest indian state"], ["Rajasthan is the largest state in India by area."])
add(["what is the capital of maharashtra", "maharashtra capital"], ["Mumbai is the capital of Maharashtra."])
add(["what is the capital of karnataka"], ["Bengaluru is the capital of Karnataka."])
add(["what is the capital of tamil nadu"], ["Chennai is the capital of Tamil Nadu."])
add(["what is the capital of west bengal"], ["Kolkata is the capital of West Bengal."])
add(["what is the capital of gujarat"], ["Gandhinagar is the capital of Gujarat."])
add(["what is the capital of rajasthan"], ["Jaipur is the capital of Rajasthan."])
add(["what is the capital of uttar pradesh"], ["Lucknow is the capital of Uttar Pradesh."])
add(["what is the capital of kerala"], ["Thiruvananthapuram is the capital of Kerala."])
add(["what is the capital of punjab"], ["Chandigarh is the capital of Punjab."])

# ---- countries: capital / currency / continent ----
C = [("India","New Delhi","rupee","Asia"),("China","Beijing","yuan","Asia"),("Japan","Tokyo","yen","Asia"),
     ("South Korea","Seoul","won","Asia"),("Thailand","Bangkok","baht","Asia"),("Nepal","Kathmandu","rupee","Asia"),
     ("Pakistan","Islamabad","rupee","Asia"),("Bangladesh","Dhaka","taka","Asia"),("Vietnam","Hanoi","dong","Asia"),
     ("Turkey","Ankara","lira","Asia"),("Saudi Arabia","Riyadh","riyal","Asia"),("France","Paris","euro","Europe"),
     ("Germany","Berlin","euro","Europe"),("Italy","Rome","euro","Europe"),("Spain","Madrid","euro","Europe"),
     ("Portugal","Lisbon","euro","Europe"),("Greece","Athens","euro","Europe"),("Netherlands","Amsterdam","euro","Europe"),
     ("Russia","Moscow","rouble","Europe"),("United Kingdom","London","pound","Europe"),("Sweden","Stockholm","krona","Europe"),
     ("Norway","Oslo","krone","Europe"),("Poland","Warsaw","zloty","Europe"),("Switzerland","Bern","franc","Europe"),
     ("United States","Washington, D.C.","dollar","North America"),("Canada","Ottawa","dollar","North America"),
     ("Mexico","Mexico City","peso","North America"),("Brazil","Brasilia","real","South America"),
     ("Argentina","Buenos Aires","peso","South America"),("Chile","Santiago","peso","South America"),
     ("Peru","Lima","sol","South America"),("Egypt","Cairo","pound","Africa"),("Kenya","Nairobi","shilling","Africa"),
     ("Nigeria","Abuja","naira","Africa"),("South Africa","Pretoria","rand","Africa"),("Ethiopia","Addis Ababa","birr","Africa"),
     ("Morocco","Rabat","dirham","Africa"),("Australia","Canberra","dollar","Oceania"),("New Zealand","Wellington","dollar","Oceania")]
for n, cap, cur, cont in C:
    add([f"what is the capital of {n}", f"capital of {n}", f"tell me the capital of {n}", f"which city is the capital of {n}",
         f"{n} capital", f"what's {n}'s capital"], [f"The capital of {n} is {cap}."])
    add([f"what is the currency of {n}", f"which currency does {n} use", f"{n} currency", f"what money is used in {n}"],
        [f"The currency of {n} is the {cur}."])
    add([f"which continent is {n} in", f"where is {n}", f"{n} is in which continent"], [f"{n} is in {cont}."])
    if n != "India":
        add([f"who is the president of {n}", f"who is the prime minister of {n}", f"who leads {n}", f"who is the leader of {n}"],
            [f"I am not sure who leads {n} today. My knowledge is small and can be out of date."])

# ---- science / geography / computing ----
F = [(["what is the largest planet", "which is the biggest planet"], "Jupiter is the largest planet in our solar system."),
     (["what is the closest star to earth", "which star is nearest to earth"], "The Sun is the closest star to Earth."),
     (["how many days are in a week"], "There are seven days in a week."),
     (["how many months are in a year"], "There are twelve months in a year."),
     (["how many days are in a year"], "There are 365 days in a year, and 366 in a leap year."),
     (["what color is the sky", "why is the sky blue"], "The sky looks blue because air scatters blue light from the Sun more than red light."),
     (["what is water made of", "formula of water"], "Water is made of hydrogen and oxygen. Its formula is H2O."),
     (["what is the largest ocean"], "The Pacific Ocean is the largest ocean on Earth."),
     (["what is the longest river in the world"], "The Nile and the Amazon are the longest rivers. Many sources say the Nile is the longest."),
     (["what is the tallest mountain in the world", "highest mountain on earth"], "Mount Everest is the tallest mountain above sea level."),
     (["what is the largest country in the world"], "Russia is the largest country in the world by area."),
     (["what is the smallest country in the world"], "Vatican City is the smallest country in the world."),
     (["what is the fastest land animal"], "The cheetah is the fastest land animal."),
     (["what is the largest animal", "biggest animal in the world"], "The blue whale is the largest animal on Earth."),
     (["what do plants need to grow"], "Plants need sunlight, water, air and nutrients from soil."),
     (["how many legs does a spider have"], "A spider has eight legs."),
     (["what is the boiling point of water"], "Water boils at 100 degrees Celsius at sea level."),
     (["what is the freezing point of water"], "Water freezes at 0 degrees Celsius."),
     (["how many planets are in the solar system"], "There are eight planets in the solar system."),
     (["which planet is closest to the sun"], "Mercury is the closest planet to the Sun."),
     (["which planet is known as the red planet"], "Mars is known as the red planet."),
     (["what is the speed of light"], "Light travels at about 300,000 kilometres per second."),
     (["what gas do we breathe in", "what do humans breathe"], "We breathe in oxygen and breathe out carbon dioxide."),
     (["how many continents are there"], "There are seven continents."),
     (["how many colors are in a rainbow"], "A rainbow has seven colors: red, orange, yellow, green, blue, indigo and violet."),
     (["how many bones are in the human body"], "An adult human body has 206 bones."),
     (["who wrote romeo and juliet"], "William Shakespeare wrote Romeo and Juliet."),
     (["who painted the mona lisa"], "Leonardo da Vinci painted the Mona Lisa."),
     (["who invented the telephone"], "Alexander Graham Bell is credited with inventing the telephone."),
     (["who discovered gravity", "who discovered the law of gravity"], "Isaac Newton described the law of gravity."),
     (["who was the first person on the moon"], "Neil Armstrong was the first person to walk on the Moon, in 1969."),
     (["who is the father of the indian nation", "who is the father of the nation of india"], "Mahatma Gandhi is called the Father of the Nation in India."),
     (["what is python", "what is the python language"], "Python is a popular programming language known for simple and readable code."),
     (["what is a neural network"], "A neural network is a model made of layers of connected units that learn patterns from data."),
     (["what is machine learning", "explain machine learning"], "Machine learning is a way for computers to learn patterns from data instead of fixed rules."),
     (["what is deep learning"], "Deep learning is machine learning with neural networks that have many layers."),
     (["what is a transformer", "what is a transformer model"], "A transformer is a neural network that uses attention to understand relations between tokens."),
     (["what is attention in a transformer"], "Attention lets each token look at other tokens and decide which ones matter most."),
     (["what is a gpu"], "A GPU is a chip that does many calculations in parallel. It makes model training much faster."),
     (["what is reinforcement learning", "explain reinforcement learning"], "Reinforcement learning trains an agent to take actions that maximize reward in an environment."),
     (["what is a tokenizer"], "A tokenizer splits text into small pieces called tokens and maps them to numbers."),
     (["what is overfitting"], "Overfitting is when a model memorizes training data and fails on new data."),
     (["what is an api"], "An API is a way for programs to talk to each other."),
     (["what is a database"], "A database is an organized store of data that programs can search and update."),
     (["what is the internet"], "The internet is a global network of connected computers."),
     (["what is a cpu"], "A CPU is the main chip of a computer. It runs program instructions."),
     (["what is ram"], "RAM is fast short-term memory that a computer uses while programs run."),
     (["what is linux"], "Linux is a free and open source operating system."),
     (["what is git"], "Git is a tool that tracks changes in code and helps teams work together."),
     (["what is a multi agent system", "explain multi agent systems"], "A multi agent system has several agents that act and interact in one environment to reach goals."),
     (["what is a simulation"], "A simulation is a computer model that imitates how a real system behaves."),
     (["how do i learn programming", "how to learn coding"], "Start with Python. Build small projects, read other code, and practice every day."),
     (["how can i study better", "tips for studying"], "Study in short focused sessions, take breaks, and test yourself instead of only re-reading."),
     (["how do i sleep better"], "Keep a fixed sleep time, avoid screens before bed, and keep your room dark and cool."),
     (["how do i stay focused"], "Remove distractions, work in 25 minute blocks, and write down one goal for each block."),
     (["how do i train a model", "how to train a language model"], "Collect data, tokenize it, define a model, train with gradient descent, and check validation loss.")]
for qs, a in F:
    add(qs, a)

def q_variant(q):
    if random.random() < .35: q = q[0].upper() + q[1:]
    return q + random.choice(["", "", "?", " please", " ?"])

data = []
for qs, ans in pairs:  # EVERY wording is covered (random sampling used to skip wordings)
    for q in qs:
        for suffix in ["", "?", " please", " ?"]:
            for _ in range(2):
                data.append([q + suffix, random.choice(ans)])
for _ in range(500):  # arithmetic
    a, b = random.randint(0, 99), random.randint(0, 99)
    op = random.choice(["+", "-", "+", "*"]) if max(a, b) < 13 or random.random() < .5 else random.choice(["+", "-"])
    if op == "*": a, b = random.randint(0, 12), random.randint(0, 12)
    r = eval(f"{a}{op}{b}"); w = {"+": "plus", "-": "minus", "*": "times"}[op]
    q = random.choice([f"what is {a} {op} {b}", f"{a} {w} {b}", f"calculate {a} {op} {b}", f"what is {a} {w} {b}", f"{a}{op}{b}"])
    data.append([q, f"{a} {op} {b} = {r}"])

out = []
for u, a in data:
    out.append({"user": u, "assistant": a})
for _ in range(1500):  # multi-turn: chain UNRELATED pairs so the bot answers the LAST question
    k = random.choice([2, 2, 3])
    out.append({"turns": random.sample(data, k)})
random.shuffle(out)
with open("data/custom.jsonl", "w") as f:
    for d in out: f.write(json.dumps(d) + "\n")
print(f"wrote {len(out)} chats -> data/custom.jsonl")
